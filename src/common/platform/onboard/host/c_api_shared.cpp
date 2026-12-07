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
 * Shared `runtime_c_api` glue — the byte-identical part of every arch's
 * onboard `runtime_c_api.cpp`. Linked into each arch's
 * `libhost_runtime.so` directly (not as a separate library) so all C ABI
 * symbols are exported from each `.so` for ChipWorker's `dlsym`.
 *
 * Works through `DeviceRunnerBase *` and dispatches arch-specific
 * behavior (`run`, `finalize`, `set_dep_gen_enabled`) through the
 * virtuals declared on `DeviceRunnerBase`. The `create_device_context`
 * factory stays per-arch since it must know the concrete `DeviceRunner`
 * subclass to `new`. The HCCL / comm entrypoints
 * (`ensure_acl_ready_ctx`, `create_comm_stream_ctx`,
 * `destroy_comm_stream_ctx`, `comm_*`) also stay per-arch — a2a3 has
 * real implementations, a5 has stubs.
 */

#include "host/host_dependency_capture_scope.h"
#include <chrono>
#include <optional>
#include "callable.h"
#include "callable_protocol.h"
#include "call_config.h"
#include "device_runner_base.h"
#include "host/context_lifecycle.h"
#include "host/dep_gen_collector.h"  // make_deps_json_path
#include "host/kernel_entry_validation.h"
#include "host/kernel_pipeline_contract.h"
#include "host/platform_compile_info.h"
#include "worker/pipeline_contract.h"
#include "prepare_callable_common.h"
#include "run_retention_probe.h"
#include "runtime_c_api.h"
#include "task_args_wire.h"
#include "native_run_context.h"

#include <acl/acl.h>
#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <pthread.h>
#include <utility>
#include <vector>

#include "common/host_span.h"
#include "common/platform_config.h"
#include "common/host_span_scope.h"
#include "common/strace.h"
#include "common/unified_log.h"
#include "host/acl_error_log.h"
#include "host_log.h"
#include "host/host_clock_alignment_log.h"
#include "host/joined_diagnostic_eligibility.h"
#include "host/raii_scope_guard.h"
#include "runtime.h"
#include "platform_comm/comm.h"

// Forward-declared (rather than `#include "dlog_pub.h"`) so this TU does not
// require CANN's toolchain include path on the host build. Resolved at link
// time against `libunified_dlog.so` / `libascendalog.so`.
extern "C" int dlog_setlevel(int moduleId, int level, int enableEvent);

// Forward-declared for the same reason: the host-orchestrated graph capture lives
// in the host_build_graph runtime .so, and its header pulls in that runtime's own
// types. Each platform .so carries weak `false` / `-1` fallbacks for the runtimes
// that capture on the device instead — see each arch's device_runner.cpp.
// Runtimes without host graph capture own no capture session.
extern "C" __attribute__((weak, visibility("hidden"))) void *dep_gen_host_graph_create_capture_session() {
    return nullptr;
}
extern "C" __attribute__((weak, visibility("hidden"))) void
dep_gen_host_graph_destroy_capture_session(void *) noexcept {}

extern "C" bool dep_gen_host_graph_active();
extern "C" int dep_gen_host_graph_emit(const char *deps_json_path);

using OnboardNativeRunContext = NativeRunContext<DeviceRunnerBase>;
// Phase entry points validate raw caller storage before beginning object
// lifetime, so the on-storage magic must remain the leading bytes.
// The carrier is compiler-laid-out Host storage. Inspect its leading tag
// before entering the lifetime of the non-standard-layout C++ object.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
static_assert(__builtin_offsetof(OnboardNativeRunContext, magic) == 0, "native-run magic must lead runtime storage");
#pragma GCC diagnostic pop

/**
 * Write a host-orchestrated run's dependency graph, at the point its capture
 * window closes.
 *
 * The graph is complete when bind returns — host_build_graph runs its
 * orchestrator there — and it lives in state private to the thread that ran it.
 * Writing it here keeps the write on that thread and ahead of any later capture,
 * which is what the alternative (writing at drain) cannot promise: a drain may
 * land on another thread, and a successor's bind resets the capture state.
 *
 * The destination comes from this run's own config rather than the runner's,
 * which a concurrent prepare deliberately leaves untouched.
 *
 * A no-op for runtimes that capture on the device: their `dep_gen_host_graph_active`
 * is the weak `false`, and their graph is emitted from the collector at drain.
 *
 * With cross-run retention on, the graph is handed to the runner's exporter
 * here instead of being serialized here: the hand-off still happens on this
 * thread, which is the whole reason this call site exists, but the file is
 * written off the submit path. The synchronous branch below is unchanged.
 */
static void emit_host_dep_gen_graph(
    DeviceRunnerBase *runner, const CallConfig &config, uint64_t run_epoch, const char *trace_attrs
) {
    if (config.enable_dep_gen == 0 || !dep_gen_host_graph_active()) return;
    if (runner->host_graph_retains_runs()) {
        // The graph moves out of this thread's capture into storage the
        // exporter owns, and the file is published off this path. A failure is
        // the exporter's sticky error, which `flush_diagnostics` and `close`
        // report; this run's result is unchanged either way.
        if (!runner->seal_host_dep_gen_graph(DfxRunConfig::from(config), run_epoch)) {
            LOG_ERROR("dep_gen host graph was not handed to the background writer (%s)", trace_attrs);
        }
        return;
    }
    const std::string deps_path = make_deps_json_path(config.output_prefix);
    const int emit_rc = dep_gen_host_graph_emit(deps_path.c_str());
    if (emit_rc != 0) {
        LOG_ERROR("dep_gen host graph emit failed (%d) — deps.json not produced (%s)", emit_rc, trace_attrs);
    }
}

extern "C" {

/* ===========================================================================
 * Runtime Implementation Functions (defined in each runtime's runtime_maker.cpp)
 * =========================================================================== */
int register_callable_impl(const ChipCallable *callable, const HostApi *api, CallableArtifacts *out);
/**
 * Perform the device write a run's bind prepared.
 *
 * The bind computes its device execution image into staging that outlives it and
 * records where the bytes go; this ships them. Two steps rather than one, so the
 * write can be ordered against something — or captured and replayed — without
 * the host graph building that produced the bytes having to run again. Consumes
 * the record: publishing twice, or publishing a bind that recorded nothing, is an
 * error, because a run whose image never reached the device must not launch. A
 * runtime whose bind writes its own image where it builds it implements this as a
 * no-op.
 */
int publish_run_image_impl(Runtime *runtime, const HostApi *api);
/**
 * One run's input staging: copy each input-bearing binding's current host bytes
 * into the device buffer the bind gave it.
 *
 * Separate from the bind because the bind settles which device buffer each
 * caller tensor uses, not what is in it. This adapter calls it from
 * `simpler_prepare_run`, after the bind. A runtime whose host orchestrator reads
 * the inputs while it builds the graph stages them inside its own bind and
 * implements this as a no-op.
 */
int copy_in_run_inputs_impl(const Runtime *runtime, const HostApi *api);
/**
 * One run's result inspection: read the device-side runtime status when it
 * failed on the device, then copy every written tensor back to the caller's
 * buffers.
 *
 * Releases nothing, so that reading a run's results and retiring the device
 * memory behind them are separately orderable — which is what a partially
 * submitted run needs, where the results are readable but the bindings must be
 * retained until quiescence is proven. `launched` distinguishes a run that
 * reached a stream, and whose device-side status is therefore readable, from one
 * that never did; it is an argument rather than an inference from the image so
 * that a failing prepare does not have to mutate what it was about to publish.
 */
int copy_back_run_outputs_impl(const Runtime *runtime, const HostApi *api, int execution_rc, int launched);
bool runtime_has_completion_feedback_impl(const Runtime *runtime) __attribute__((weak));
void runtime_collect_completion_feedback_impl(const Runtime *runtime, const HostApi *api) __attribute__((weak));
/**
 * End the tensor bindings the bind recorded, releasing each the way its
 * provenance requires.
 */
int release_run_bindings_impl(Runtime *runtime, const HostApi *api);
extern "C" int set_run_ccu_workspace_impl(Runtime *, uint64_t) __attribute__((weak));
extern "C" int acquire_hbg_urma_run(void *, const uint64_t *, int32_t, UrmaRunLease *) __attribute__((weak));
__attribute__((weak)) int concurrent_native_prepare_supported_impl(void) { return PTO_NATIVE_PREPARE_UNAVAILABLE; }
/**
 * Whether this runtime publishes a device-teardown report.
 *
 * The onboard platform runner is shared by every runtime built against it, so
 * the record it keeps is not by itself a statement about coverage. This is the
 * per-runtime gate that decides whether the record is a supported public
 * answer; a runtime that does not override it publishes nothing, which the
 * reader sees as "no observation" rather than as a teardown that did nothing.
 */
__attribute__((weak)) int teardown_report_supported_impl(void) { return 0; }
/**
 * Whether this runtime may have one run's native submission ordered behind
 * another's, so that a second run reaches the device while the first is still
 * executing.
 *
 * Per-runtime for the same reason the teardown report is: the platform runner is
 * shared, and what decides whether two launched runs are safe is the runtime's
 * own per-run state. A runtime that does not override this keeps the serial
 * path, where one run reaches the device at a time.
 */
__attribute__((weak)) int joined_native_launch_supported_impl(void) { return 0; }
/**
 * Whether this runtime's diagnostics collector can hold two runs open while
 * one of them is ordered behind the other.
 *
 * Deliberately separate from `joined_native_launch_supported_impl`, which every
 * onboard runtime defines strongly: overloading that one would make ordinary
 * non-diagnostic early enqueue on those runtimes start depending on swimlane
 * bucket capacity. A runtime that does not override this keeps today's
 * behaviour, where any diagnostic on either side refuses a join.
 */
__attribute__((weak)) int joined_diagnostic_launch_supported_impl(void) { return 0; }
/**
 * Whether this runtime has a producer that reads a task's arguments at that
 * task's own boundaries.
 *
 * A record's content is that task's only if it was read when the task was
 * dispatched and when it completed. Where no AICPU thread observes those
 * instants — a5 `host_build_graph` on its AICore Scheduler route, whose on-core
 * schedulers both dispatch and complete — there is nothing to read them at, and
 * a snapshot taken at the run's boundaries would report a consumer's input from
 * before its producer ran, and a chain's final value as every writer's output,
 * under the per-task stage labels every other path uses.
 *
 * Answered per runtime and not per bind. That route also keeps an
 * AICPU-scheduled fallback, selected inside the bind from the graph's own task
 * kinds and from nothing a caller states, so an answer that followed the route
 * would make a diagnostic's availability depend on whether a graph happened to
 * hold a task the resident route declines.
 *
 * A runtime that does not override this has established no capture, and
 * `simpler_prepare_run` refuses a request for one.
 */
__attribute__((weak)) int args_dump_capture_supported_impl(void) { return 0; }
/**
 * Whether a successor may be prepared into a shared arena bank beside the run
 * executing out of it.
 *
 * Asked only where two live runs select the same bank, so the question is
 * always "may this bind rewrite regions another run is still reading". Only the
 * runtime can answer it, from its own per-run state — and a runtime that has
 * not answered has not established anything, so the default is **no**. The
 * caller reads that as `PREPARED_INCOMPATIBLE` and prepares the successor after
 * its predecessor's fence, which is the behaviour that route had before a
 * second run could be prepared at all.
 *
 * A runtime whose arena regions are per-run never reaches this: its successor
 * gets its own bank from the slot lease and shares nothing to rule on.
 */
__attribute__((weak)) int prepared_run_config_compatible_impl(
    const HostApi * /*api*/, const uint64_t * /*ring_task_window*/, const uint64_t * /*ring_heap*/,
    const uint64_t * /*ring_dep_pool*/
) {
    return 0;
}

/* ===========================================================================
 * Context-bound HostApi functions passed to runtime implementations.
 * =========================================================================== */

static void *device_malloc(void *runner_ctx, size_t size) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->allocate_tensor(size);
    } catch (...) {
        return nullptr;
    }
}

static void device_free(void *runner_ctx, void *dev_ptr) {
    if (runner_ctx == nullptr || dev_ptr == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->free_tensor(dev_ptr);
    } catch (...) {}
}

static int copy_to_device(void *runner_ctx, void *dev_ptr, const void *host_ptr, size_t size) {
    if (runner_ctx == nullptr || dev_ptr == nullptr || host_ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->copy_to_device(dev_ptr, host_ptr, size);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static int copy_from_device(void *runner_ctx, void *host_ptr, const void *dev_ptr, size_t size) {
    if (runner_ctx == nullptr || host_ptr == nullptr || dev_ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->copy_from_device(host_ptr, dev_ptr, size);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static void *register_device_memory_to_host(void *runner_ctx, void *dev_ptr, size_t bytes) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->register_device_memory_to_host(dev_ptr, bytes);
    } catch (...) {
        return nullptr;
    }
}

static void unregister_device_memory_from_host(void *runner_ctx, void *dev_ptr) {
    if (runner_ctx == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->unregister_device_memory_from_host(dev_ptr);
    } catch (...) {}
}

static void *acquire_child_memory_host_view(void *runner_ctx, void *dev_ptr, size_t bytes) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_child_memory_host_view(dev_ptr, bytes);
    } catch (...) {
        return nullptr;
    }
}

static int device_memset(void *runner_ctx, void *dev_ptr, int value, size_t size) {
    if (runner_ctx == nullptr || dev_ptr == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->device_memset(dev_ptr, value, size);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static void get_retained_temp_buffer(void *runner_ctx, uint32_t pipeline_slot, void **addr, size_t *size) {
    if (runner_ctx == nullptr) {
        if (addr != nullptr) *addr = nullptr;
        if (size != nullptr) *size = 0;
        return;
    }
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->get_retained_temp_buffer(pipeline_slot, addr, size);
    } catch (...) {
        if (addr != nullptr) *addr = nullptr;
        if (size != nullptr) *size = 0;
    }
}

static void set_retained_temp_buffer(void *runner_ctx, uint32_t pipeline_slot, void *addr, size_t size) {
    if (runner_ctx == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->set_retained_temp_buffer(pipeline_slot, addr, size);
    } catch (...) {}
}

static int
acquire_retained_temp(void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out) {
    if (runner_ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->acquire_retained_temp(pipeline_slot, bytes, addr_out, size_out);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static int acquire_scheduler_state_storage(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **device_out, void **host_out
) {
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->acquire_scheduler_state_storage(pipeline_slot, bytes, alignment, device_out, host_out);
    } catch (...) {
        return -1;
    }
}

static int acquire_scheduler_notifications(
    void *runner_ctx, uint32_t slot, SchedulerNotificationPurpose purpose, size_t count, SchedulerDoneNotifications *out
) {
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_scheduler_notifications(slot, purpose, count, out);
    } catch (const std::exception &error) {
        LOG_ERROR("scheduler notification acquire failed: %s", error.what());
        return -1;
    } catch (...) {
        return -1;
    }
}

static void record_scheduler_runtime_mode(void *runner_ctx, uint32_t pipeline_slot, uint32_t mode) {
    (void)pipeline_slot;
    if (runner_ctx == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->record_scheduler_runtime_mode(mode);
    } catch (...) {}
}

static int
acquire_graph_staging(void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **staging_out) {
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->acquire_graph_staging(pipeline_slot, bytes, alignment, staging_out);
    } catch (...) {
        return -1;
    }
}

static int publish_graph_section(
    void *runner_ctx, uint32_t pipeline_slot, const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out
) {
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->publish_graph_section(pipeline_slot, bytes, length, source_out, base_out);
    } catch (...) {
        return -1;
    }
}

static void get_graph_staging(void *runner_ctx, uint32_t pipeline_slot, void **addr, size_t *size) {
    if (addr != nullptr) *addr = nullptr;
    if (size != nullptr) *size = 0;
    if (runner_ctx == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)->get_graph_staging(pipeline_slot, addr, size);
    } catch (...) {}
}

static std::shared_ptr<void> get_orchestration_scratch(void *runner_ctx, uint32_t slot) {
    return runner_ctx == nullptr ? std::shared_ptr<void>{} :
                                   static_cast<DeviceRunnerBase *>(runner_ctx)->get_orchestration_scratch(slot);
}
static void set_orchestration_scratch(void *runner_ctx, uint32_t slot, std::shared_ptr<void> scratch) {
    if (runner_ctx != nullptr)
        static_cast<DeviceRunnerBase *>(runner_ctx)->set_orchestration_scratch(slot, std::move(scratch));
}

static std::shared_ptr<void> get_prepare_plan(void *runner_ctx, uint32_t slot) {
    return static_cast<DeviceRunnerBase *>(runner_ctx)->get_prepare_plan(slot);
}
static void set_prepare_plan(void *runner_ctx, uint32_t slot, uint64_t epoch, std::shared_ptr<void> plan) {
    static_cast<DeviceRunnerBase *>(runner_ctx)->set_prepare_plan(slot, epoch, std::move(plan));
}

static std::shared_ptr<void>
acquire_callable_calendar_cache(void *runner_ctx, int32_t callable_id, HostCalendarCacheFactory factory) {
    return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_callable_calendar_cache(callable_id, factory);
}

static int
acquire_sm_mirror(void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out) {
    if (addr_out != nullptr) *addr_out = nullptr;
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->acquire_sm_mirror(pipeline_slot, bytes, alignment, addr_out);
    } catch (...) {
        return -1;
    }
}

static int acquire_run_image_staging(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, size_t alignment, void **addr_out,
    size_t image_reference_count
) {
    if (addr_out != nullptr) *addr_out = nullptr;
    if (runner_ctx == nullptr) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->acquire_run_image_staging(pipeline_slot, bytes, alignment, addr_out, image_reference_count);
    } catch (...) {
        return -1;
    }
}

static uint64_t upload_chip_callable_buffer_wrapper(void *runner_ctx, const void *callable) {
    if (runner_ctx == nullptr) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->upload_chip_callable_buffer(static_cast<const ChipCallable *>(callable));
    } catch (...) {
        return 0;
    }
}

static uint32_t get_chip_swimlane_level(void *runner_ctx) {
    if (runner_ctx == nullptr) return 0;
    return static_cast<DeviceRunnerBase *>(runner_ctx)->chip_swimlane_level();
}

static int get_pmu_enabled(void *runner_ctx) {
    if (runner_ctx == nullptr) return 0;
    return static_cast<DeviceRunnerBase *>(runner_ctx)->pmu_enabled() ? 1 : 0;
}

static bool publish_chip_swimlane_extension(
    void *runner_ctx, uint64_t run_epoch, ChipSwimlaneExtensionSection section, const char *json_value, size_t json_size
) {
    return runner_ctx != nullptr && static_cast<DeviceRunnerBase *>(runner_ctx)
                                        ->publish_chip_swimlane_extension(run_epoch, section, json_value, json_size);
}

static void *host_phase_pool_arm(void *runner_ctx, uint32_t pipeline_slot, int producer_wants_records) {
    if (runner_ctx == nullptr) return nullptr;
    return static_cast<DeviceRunnerBase *>(runner_ctx)->host_phase_pool_arm(pipeline_slot, producer_wants_records != 0);
}

static void
host_phase_pool_finish(void *runner_ctx, uint32_t pipeline_slot, uint64_t submitted_tasks, uint64_t invocation_id) {
    if (runner_ctx == nullptr) return;
    static_cast<DeviceRunnerBase *>(runner_ctx)->host_phase_pool_finish(pipeline_slot, submitted_tasks, invocation_id);
}

static int setup_static_arena_wrapper(
    void *runner_ctx, uint32_t pipeline_slot, RegionBanks banks, size_t gm_heap_size, size_t gm_sm_size,
    size_t runtime_arena_size
) {
    if (runner_ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        auto *runner = static_cast<DeviceRunnerBase *>(runner_ctx);
        const PipelineContract *contract = get_pipeline_contract();
        const PipelineResource *heap =
            contract != nullptr ? find_pipeline_resource(*contract, PTO_PIPELINE_GM_HEAP) : nullptr;
        const bool pooled_heap = heap != nullptr && heap->resource_class == PTO_PIPELINE_POOLED_SCRATCH;
        const PipelineResource *image =
            contract != nullptr ? find_pipeline_resource(*contract, PTO_PIPELINE_RUNTIME_IMAGE) : nullptr;
        const bool shared_runtime_arena = image != nullptr && image->resource_class == PTO_PIPELINE_POOLED_SCRATCH;
        return runner->setup_static_arena(
            pipeline_slot, banks, pooled_heap, gm_heap_size, gm_sm_size, runtime_arena_size, shared_runtime_arena
        );
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static void *acquire_pooled_gm_heap_wrapper(void *runner_ctx, uint32_t pipeline_slot, uint32_t arena_bank) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_pooled_gm_heap(pipeline_slot, arena_bank);
    } catch (...) {
        return nullptr;
    }
}

static void *acquire_pooled_gm_sm_wrapper(void *runner_ctx, uint32_t arena_bank) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_pooled_gm_sm(arena_bank);
    } catch (...) {
        return nullptr;
    }
}

static void *acquire_pooled_runtime_arena_wrapper(void *runner_ctx, uint32_t arena_bank) {
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->acquire_pooled_runtime_arena(arena_bank);
    } catch (...) {
        return nullptr;
    }
}

static bool lookup_prebuilt_runtime_arena_cache_wrapper(
    void *runner_ctx, uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void **gm_heap_base,
    void **sm_base, void **runtime_arena_base, size_t *runtime_off, const void **image_data, size_t *image_size
) {
    if (runner_ctx == nullptr) return false;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)
            ->lookup_prebuilt_runtime_arena_cache(
                arena_bank, hash, key_data, key_size, gm_heap_base, sm_base, runtime_arena_base, runtime_off,
                image_data, image_size
            );
    } catch (...) {
        return false;
    }
}

static void mark_prebuilt_runtime_arena_cached_wrapper(
    void *runner_ctx, uint32_t arena_bank, uint64_t hash, const void *key_data, size_t key_size, void *gm_heap_base,
    void *sm_base, void *runtime_arena_base, size_t runtime_off, const void *image_data, size_t image_size
) {
    if (runner_ctx == nullptr) return;
    try {
        static_cast<DeviceRunnerBase *>(runner_ctx)
            ->mark_prebuilt_runtime_arena_cached(
                arena_bank, hash, key_data, key_size, gm_heap_base, sm_base, runtime_arena_base, runtime_off,
                image_data, image_size
            );
    } catch (...) {}
}

static const void *get_run_result(void *runner_ctx, uint32_t pipeline_slot, uint64_t run_epoch, size_t *bytes_out) {
    if (bytes_out != nullptr) *bytes_out = 0;
    if (runner_ctx == nullptr) return nullptr;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->device_run_result(pipeline_slot, run_epoch, bytes_out);
    } catch (...) {
        if (bytes_out != nullptr) *bytes_out = 0;
        return nullptr;
    }
}

// Weak no-op default lives in device_runner_base.cpp; tensormap_and_ringbuffer
// links a strong override that builds + caches the prebuilt runtime-arena.
// simpler_init calls it directly for the fork-constant ring sizing.
extern "C" int prewarm_config_impl(
    const HostApi *api, const uint64_t *ring_task_window, const uint64_t *ring_heap, const uint64_t *ring_dep_pool
);

// One immutable function table is shared by all runners. Each HostApi value
// binds it to a specific runner and immutable per-run slot/bank selection.
static int
declare_caller_device_writes(void *runner_ctx, uint64_t run_id, const CallerBufferSpan *spans, uint32_t count) {
    if (runner_ctx == nullptr || (count != 0 && spans == nullptr)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        std::vector<CallerDeviceBuffers::Span> written(count);
        for (uint32_t i = 0; i < count; ++i) {
            written[i] = CallerDeviceBuffers::Span{spans[i].addr, spans[i].bytes};
        }
        std::size_t unresolved = 0;
        if (!static_cast<DeviceRunnerBase *>(runner_ctx)
                 ->declare_caller_buffer_writes(run_id, written.data(), written.size(), &unresolved)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (unresolved != 0) {
            // Recorded, but not for every span the run named: an address this context cannot
            // resolve to a caller mint is an unknown owner, not an absent producer. The fence is
            // exactly as wide as what was recorded, so those bytes read as having no declared
            // producer — which is why this is said out loud rather than skipped silently.
            LOG_WARN(
                "declare_caller_device_writes: %zu of %u produced span(s) name no caller or native-domain allocation "
                "of this "
                "device context; their bytes carry no readable-yet fence for a concurrently preparing run",
                unresolved, count
            );
        }
        return 0;
    } catch (...) {
        // Reported, never swallowed: a statement that was not recorded reads to every other run as
        // a buffer with no producer, so proceeding would serve bytes this run has not written.
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static int caller_device_span_written_by_other_run(void *runner_ctx, uint64_t run_id, uint64_t addr, uint64_t bytes) {
    if (runner_ctx == nullptr) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->caller_buffer_written_by_other_run(run_id, addr, bytes) ?
                   1 :
                   0;
    } catch (...) {
        // Unreadable is the safe answer to a question that could not be answered: refusing one
        // access beats serving bytes a producer may not have written.
        return 1;
    }
}

static int
stage_launch_metadata(void *runner_ctx, uint32_t pipeline_slot, const HostMetadataRegion *regions, size_t count) {
    if (runner_ctx == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(runner_ctx)->stage_launch_metadata(pipeline_slot, regions, count);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static int stage_owned_references(
    void *ctx, uint32_t slot, const HostMetadataRegion *regions, size_t count, std::vector<HbgImageReference> *owner
) {
    if (!ctx) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->stage_launch_metadata(slot, regions, count, owner);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static const HostApiOps g_host_api_ops = {
    .device_malloc = device_malloc,
    .device_free = device_free,
    .copy_to_device = copy_to_device,
    .copy_from_device = copy_from_device,
    .register_device_memory_to_host = register_device_memory_to_host,
    .unregister_device_memory_from_host = unregister_device_memory_from_host,
    .acquire_child_memory_host_view = acquire_child_memory_host_view,
    .device_memset = device_memset,
    .get_retained_temp_buffer = get_retained_temp_buffer,
    .set_retained_temp_buffer = set_retained_temp_buffer,
    .acquire_retained_temp = acquire_retained_temp,
    .acquire_graph_staging = acquire_graph_staging,
    .publish_graph_section = publish_graph_section,
    .get_graph_staging = get_graph_staging,
    .acquire_scheduler_state_storage = acquire_scheduler_state_storage,
    .record_scheduler_runtime_mode = record_scheduler_runtime_mode,
    .acquire_sm_mirror = acquire_sm_mirror,
    .acquire_run_image_staging = acquire_run_image_staging,
    .setup_static_arena = setup_static_arena_wrapper,
    .acquire_pooled_gm_heap = acquire_pooled_gm_heap_wrapper,
    .acquire_pooled_gm_sm = acquire_pooled_gm_sm_wrapper,
    .acquire_pooled_runtime_arena = acquire_pooled_runtime_arena_wrapper,
    .lookup_prebuilt_runtime_arena_cache = lookup_prebuilt_runtime_arena_cache_wrapper,
    .mark_prebuilt_runtime_arena_cached = mark_prebuilt_runtime_arena_cached_wrapper,
    .upload_chip_callable_buffer = upload_chip_callable_buffer_wrapper,
    .get_chip_swimlane_level = get_chip_swimlane_level,
    .get_pmu_enabled = get_pmu_enabled,
    .host_phase_pool_arm = host_phase_pool_arm,
    .host_phase_pool_finish = host_phase_pool_finish,
    .publish_chip_swimlane_extension = publish_chip_swimlane_extension,
    .get_run_result = get_run_result,
    .declare_caller_device_writes = declare_caller_device_writes,
    .caller_device_span_written_by_other_run = caller_device_span_written_by_other_run,
    .get_orchestration_scratch = get_orchestration_scratch,
    .set_orchestration_scratch = set_orchestration_scratch,
    .get_prepare_plan = get_prepare_plan,
    .set_prepare_plan = set_prepare_plan,
    .stage_launch_metadata = stage_launch_metadata,
    .acquire_scheduler_notifications = acquire_scheduler_notifications,
    .launch_owns_execution_image = true,
    .stage_owned_references = stage_owned_references,
    .acquire_callable_calendar_cache = acquire_callable_calendar_cache,
};

/* ===========================================================================
 * Public C API (resolved by ChipWorker via dlsym)
 *
 * `create_device_context` stays per-arch (must know the concrete
 * `DeviceRunner` subclass to `new`); everything else routes through
 * `DeviceRunnerBase *`.
 * =========================================================================== */

void destroy_device_context(DeviceContextHandle ctx) {
    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    if (runner != nullptr && runner->external_buffer_borrows_live()) {
        LOG_ERROR("destroy_device_context: external buffer consumers still hold this context");
        return;
    }
    if (runner != nullptr && runner->prepared_storage_in_use()) {
        LOG_ERROR("destroy_device_context: prepared resources still reference this context");
        return;
    }
    if (runner != nullptr && runner->native_runs_outstanding()) {
        LOG_ERROR("destroy_device_context: refusing to destroy a context with an unfinalized native run");
        return;
    }
    // A failed close can leave any subset of the stream, event, and argument
    // handles live. Keep their owner until the caller finishes closing it.
    if (runner != nullptr && runner->kernel_resources_live()) {
        LOG_ERROR("destroy_device_context: refusing to destroy an unclosed kernel context; leaving it alive");
        return;
    }
    if (runner != nullptr && runner->terminal_backing_retained()) {
        LOG_ERROR("destroy_device_context: terminal backing requires close retry; leaving context alive");
        return;
    }
    delete runner;
}

size_t get_runtime_size(void) { return sizeof(OnboardNativeRunContext); }

size_t get_runtime_alignment(void) { return alignof(OnboardNativeRunContext); }

void *device_malloc_ctx(DeviceContextHandle ctx, size_t size) {
    if (ctx == NULL) return NULL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->allocate_caller_buffer(size);
    } catch (...) {
        return NULL;
    }
}

int device_adopt_caller_buffer_ctx(
    DeviceContextHandle ctx, void *base, size_t logical_bytes, size_t physical_bytes,
    CallerStorageReleaseFn release_storage, void *storage
) {
    if (std::strcmp(get_platform(), "a2a3") != 0) return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->adopt_caller_buffer(
            base, logical_bytes, physical_bytes, release_storage, storage
        );
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

void device_free_ctx(DeviceContextHandle ctx, void *dev_ptr) {
    if (ctx == NULL || dev_ptr == NULL) return;
    try {
        // The same guarded release the recording mint pairs with, so this legacy entry cannot
        // release an allocation a run may still reach, nor leave the table holding an address
        // whose pages are gone. It returns void, so a refusal can only be logged — which is
        // still the right outcome: not freeing is recoverable, freeing under a live borrow is
        // not. `device_free_caller_buffer_ctx` is the entry that reports it.
        (void)static_cast<DeviceRunnerBase *>(ctx)->free_caller_buffer(dev_ptr);
    } catch (...) {}
}

int device_free_caller_buffer_ctx(DeviceContextHandle ctx, void *dev_ptr) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    if (dev_ptr == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->free_caller_buffer(dev_ptr);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_borrow_caller_buffers_ctx(
    DeviceContextHandle ctx, const CallerBufferSpan *spans, uint32_t count, uint64_t borrow_id
) {
    if (ctx == NULL || borrow_id == 0) return PTO_RUNTIME_ERR_INTERNAL;
    if (count != 0 && spans == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        std::vector<CallerDeviceBuffers::Span> resolved(count);
        for (uint32_t i = 0; i < count; ++i) {
            resolved[i] = CallerDeviceBuffers::Span{spans[i].addr, spans[i].bytes};
        }
        const bool held =
            static_cast<DeviceRunnerBase *>(ctx)->borrow_caller_buffers(borrow_id, resolved.data(), resolved.size());
        return held ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_register_domain_owner_ctx(
    DeviceContextHandle ctx, uint64_t session, uint64_t allocation, const CallerBufferSpan *spans, uint32_t count
) {
    if (ctx == nullptr || spans == nullptr || count == 0) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        std::vector<CallerDeviceBuffers::Span> views(count);
        for (uint32_t i = 0; i < count; ++i)
            views[i] = {spans[i].addr, spans[i].bytes};
        return static_cast<DeviceRunnerBase *>(ctx)->register_domain_buffer_owner(
                   session, allocation, views.data(), views.size()
               ) ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_domain_owner_registered_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->has_domain_buffer_owner(session, allocation) ? 1 : 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_begin_domain_session_release_ctx(DeviceContextHandle ctx, uint64_t session) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->begin_domain_session_release(session) ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_finish_domain_session_release_ctx(DeviceContextHandle ctx, uint64_t session, int outcome) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->finish_domain_session_release(session, outcome) ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_begin_domain_release_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->begin_domain_buffer_release(session, allocation) ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_finish_domain_release_ctx(DeviceContextHandle ctx, uint64_t session, uint64_t allocation, int outcome) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->finish_domain_buffer_release(session, allocation, outcome) ?
                   0 :
                   PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

void device_release_caller_buffers_ctx(DeviceContextHandle ctx, uint64_t borrow_id, int keep) {
    if (ctx == NULL || borrow_id == 0) return;
    try {
        static_cast<DeviceRunnerBase *>(ctx)->release_caller_buffers(borrow_id, keep != 0);
    } catch (...) {}
}

void device_retain_caller_buffers_retryable_ctx(DeviceContextHandle ctx, uint64_t borrow_id, uint64_t run_epoch) {
    if (ctx == NULL || borrow_id == 0) return;
    try {
        static_cast<DeviceRunnerBase *>(ctx)->retain_caller_buffers_retryable(borrow_id, run_epoch);
    } catch (...) {}
}

void device_settle_retained_caller_buffers_ctx(
    DeviceContextHandle ctx, uint64_t borrow_id, uint64_t run_epoch, int proven_done
) {
    if (ctx == NULL || borrow_id == 0 || run_epoch == 0) return;
    try {
        static_cast<DeviceRunnerBase *>(ctx)->settle_retained_caller_buffers(borrow_id, run_epoch, proven_done != 0);
    } catch (...) {}
}

int copy_to_device_ctx(DeviceContextHandle ctx, void *dev_ptr, const void *host_ptr, size_t size) {
    if (ctx == NULL || dev_ptr == NULL || host_ptr == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->copy_to_device(dev_ptr, host_ptr, size);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int copy_from_device_ctx(DeviceContextHandle ctx, void *host_ptr, const void *dev_ptr, size_t size) {
    if (ctx == NULL || host_ptr == NULL || dev_ptr == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->copy_from_device(host_ptr, dev_ptr, size);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

namespace {

/** This runner's teardown-proof storage, for the shared lifecycle operations. */
TeardownProofSlot proof_slot(DeviceRunnerBase *runner) {
    TeardownProofSlot slot;
    slot.ctx = runner;
    slot.get = [](void *ctx) {
        return static_cast<DeviceRunnerBase *>(ctx)->teardown_proof();
    };
    slot.set = [](void *ctx, TeardownProof proof) {
        static_cast<DeviceRunnerBase *>(ctx)->set_teardown_proof(proof);
    };
    return slot;
}

}  // namespace

int finalize_device(DeviceContextHandle ctx) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    // Teardown clears the registry, so it is ordered against registration and
    // unregistration. Initialization still relies on the caller contract.
    std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
    try {
        const int rc = runner->validate_current_context();
        if (rc != 0) return rc;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (runner->execution_mode_latch().is_kernel() && runner->native_runs_outstanding())
        return PTO_RUNTIME_ERR_INVALID_STATE;
    runner->set_program_initialized(false);
    if (runner->native_runs_outstanding() && runner->execution_mode_latch().latched_mode() == SIMPLER_MODE_PROGRAM &&
        (!runner->can_accept_run() || runner->terminal_reset_confirmed())) {
        runner->set_teardown_proof(TeardownProof::Unresolved);
        try {
            const int rc = runner->finalize();
            if (rc != 0) return rc;
            if (!runner->terminal_reset_confirmed()) return PTO_RUNTIME_ERR_INTERNAL;
            // Carrier storage is caller-owned and terminally retained. Reset
            // invalidates device readers, not an unknown C++ object lifetime.
            runner->abandon_native_run_owners_after_reset();
            return 0;
        } catch (...) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    ContextTeardownSteps steps;
    steps.ctx = runner;
    steps.runs_outstanding = [](void *c) {
        const bool outstanding = static_cast<DeviceRunnerBase *>(c)->native_runs_outstanding();
        if (outstanding) LOG_ERROR("finalize_device: native run must be finalized first");
        return outstanding;
    };
    // Publish whatever is still retained before any collector storage is
    // released. A no-op on a collector that retains no run, which is the
    // default.
    steps.publish_retained = [](void *c) {
        static_cast<DeviceRunnerBase *>(c)->finish_retained_runs();
    };
    steps.cleanup = [](void *c) {
        return static_cast<DeviceRunnerBase *>(c)->finalize();
    };
    return run_context_teardown(steps, proof_slot(runner));
}

// Private native admission proof. A terminal teardown can return zero while
// abandoning unresolved owners, so its return code alone cannot admit a successor.
int simpler_execution_environment_releasable_ctx(DeviceContextHandle ctx) {
    if (ctx == nullptr) return 0;
    try {
        auto *runner = static_cast<DeviceRunnerBase *>(ctx);
        std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
        return may_initialize_context(
                   runner->teardown_proof(), runner->native_runs_outstanding(), runner->device_id() >= 0
               ) ?
                   1 :
                   0;
    } catch (...) {
        return 0;
    }
}

const char *simpler_get_init_error_ctx(DeviceContextHandle ctx) {
    return ctx == nullptr ? nullptr : static_cast<DeviceRunnerBase *>(ctx)->initialization_error();
}

int simpler_init(
    DeviceContextHandle ctx, int device_id, const uint8_t *aicpu_binary, size_t aicpu_size,
    const uint8_t *aicore_binary, size_t aicore_size, const uint8_t *dispatcher_binary, size_t dispatcher_size,
    const CallConfig *prewarm_config, int enable_sdma, const void *sdma_warmup_binary, uint64_t sdma_warmup_size
) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;

    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);

    // Latching the identity is the first thing this entry does, so a context
    // that already belongs to kernel mode is refused before any process- or
    // runner-state mutation below. Latching PROGRAM is idempotent, which is
    // what lets an init -> finalize -> init sequence on the same device run
    // again.
    const int latch_rc = runner->execution_mode_latch().latch(SIMPLER_MODE_PROGRAM);
    if (latch_rc != 0) {
        LOG_ERROR("simpler_init: refused — this context already belongs to kernel mode");
        return latch_rc;
    }

    // Mode isolation first, then this handle's own lifecycle. The refusal
    // below touches no resource and leaves the context exactly as it was, so a
    // caller that goes on to close it properly keeps whatever proof that close
    // earns. Latching PROGRAM is idempotent and therefore says nothing about
    // whether this context is already live, which is what the check decides
    // from instead.
    const TeardownProofSlot slot = proof_slot(runner);
    const ContextInitAdmission admission =
        admit_context_init(slot, runner->native_runs_outstanding(), runner->device_id() >= 0);
    if (admission != ContextInitAdmission::Admitted) {
        LOG_ERROR(
            "simpler_init: refused — this context must be finalized cleanly before it is initialized again "
            "(reason %u, teardown proof %u, device_id %d)",
            static_cast<unsigned>(admission), static_cast<unsigned>(runner->teardown_proof()), runner->device_id()
        );
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    runner->set_program_initialized(false);
    runner->clear_initialization_error();

    // Admitted, so the proof is already spent: every step from here on is a
    // post-consume one, and each exit records that this context is no longer
    // proved.
    //
    // Workspace ownership and its optional limit precede the eager prewarm's
    // device allocations. Borrowed init installs the same ledger separately.
    ContextInstallSteps install_steps;
    install_steps.ctx = runner;
    install_steps.install_workspace = [](void *c) {
        auto *self = static_cast<DeviceRunnerBase *>(c);
        const int workspace_rc = self->install_staged_workspace();
        if (workspace_rc != 0) {
            LOG_ERROR("simpler_init: workspace ownership management could not be installed: %d", workspace_rc);
        }
        return workspace_rc;
    };
    install_steps.clear_staging = [](void *c) {
        static_cast<DeviceRunnerBase *>(c)->clear_staged_workspace();
    };
    // CANN dlog must be levelled BEFORE the device context is opened
    // (rtSetDevice inside attach_current_thread): CANN snapshots the
    // device-side log session's level at context-open time, so a later
    // dlog_setlevel is a no-op for the device side. HostLogger is already bound
    // to the process-owned state by ChipWorker before this call. Skipped when
    // ASCEND_GLOBAL_LOG_LEVEL is externally configured — CANN keeps that.
    install_steps.configure_logging = [](void *) {
        HostLogger::get_instance().configure_cann_log_level(dlog_setlevel);
    };
    const int install_rc = run_context_install(install_steps, slot);
    if (install_rc != 0) return install_rc;

    // Every exit below is past the consume above, so each one records that
    // this context's state is no longer proved. A caller must close it before
    // it may initialize again.
    int rc;
    try {
        rc = runner->attach_current_thread(device_id);
    } catch (...) {
        runner->mark_teardown_unresolved();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        runner->mark_teardown_unresolved();
        return rc;
    }

    // Transfer ownership of the executor binaries to the runner. Subsequent
    // simpler_register_callable / simpler_run invocations reuse them — no per-run
    // binary push across the C ABI.
    try {
        std::vector<uint8_t> aicpu_vec(aicpu_binary, aicpu_binary + aicpu_size);
        std::vector<uint8_t> aicore_vec(aicore_binary, aicore_binary + aicore_size);
        runner->set_executors(std::move(aicpu_vec), std::move(aicore_vec));
        // Dispatcher SO bytes are passed alongside the executors. Onboard
        // requires a non-empty buffer: BootstrapDispatcher reads from it to
        // upload the dispatcher + inner SO bundle through
        // libaicpu_extend_kernels. If the caller drives _ChipWorker.init
        // directly without a dispatcher path, this stays empty and the
        // ensure_device_initialized call below fails fast with a clear message.
        if (dispatcher_binary != NULL && dispatcher_size > 0) {
            std::vector<uint8_t> dispatcher_vec(dispatcher_binary, dispatcher_binary + dispatcher_size);
            runner->set_dispatcher_binary(std::move(dispatcher_vec));
        }
        // Recorded before the bring-up below, which provisions the workspace and
        // publishes its addresses in the same one-shot simpler_aicpu_init launch.
        const uint8_t *warmup_bytes = static_cast<const uint8_t *>(sdma_warmup_binary);
        std::vector<uint8_t> warmup_vec;
        if (warmup_bytes != NULL && sdma_warmup_size > 0) {
            warmup_vec.assign(warmup_bytes, warmup_bytes + sdma_warmup_size);
        }
        runner->set_dma_workspace_request(enable_sdma != 0, std::move(warmup_vec));
    } catch (...) {
        runner->mark_teardown_unresolved();
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Eagerly run the one-shot device setup: create persistent AICPU/AICore
    // streams, upload the dispatcher + inner SO bundle, resolve the per-symbol
    // rtFuncHandle for per-task launch, and provision + publish + warm the
    // async-DMA workspaces — so the first simpler_register_callable / simpler_run
    // does not pay any of these costs. Streams live until finalize_device; the
    // cached rtFuncHandle on LoadAicpuOp and the preinstall file both live until
    // ~DeviceRunner.
    try {
        rc = runner->ensure_device_initialized();
    } catch (...) {
        runner->mark_teardown_unresolved();
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        runner->mark_teardown_unresolved();
        return rc;
    }

    // Prebuilt runtime-arena prewarm: the device is up, so build + cache the
    // arena for the fork-constant ring sizing now. trb provides a strong
    // prewarm_config_impl; other runtimes link the weak no-op. Only the ring
    // sizing is read.
    if (prewarm_config != NULL) {
        try {
            // Prewarm allocates the context's arena regions before any run
            // exists; give it the context epoch so those blocks are owned by
            // the context rather than a run.
            DeviceRunnerBase::PrepareWorkspaceScope prewarm_workspace(0, WorkspaceManager::kContextEpoch);
            const HostApi prewarm_api(runner, 0, 0, 0, &g_host_api_ops);
            rc = prewarm_config_impl(
                &prewarm_api, prewarm_config->runtime_env.ring_task_window, prewarm_config->runtime_env.ring_heap,
                prewarm_config->runtime_env.ring_dep_pool
            );
        } catch (...) {
            runner->mark_teardown_unresolved();
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (rc != 0) {
            runner->mark_teardown_unresolved();
            return rc;
        }
    }
    runner->set_program_initialized(true);
    return 0;
}

/* ===========================================================================
 * Per-callable_id preparation
 * =========================================================================== */

/**
 * Upload and record one callable on `runner`, leaving the AICPU-side
 * registration launch to the caller: program mode brings the device up lazily
 * and launches on the runner's own AICPU stream, kernel mode is already up and
 * launches on the kernel context's. `needs_aicpu_register` reports whether
 * that launch is owed — hbg resolves its orchestration host-side and owes
 * none.
 */
static int record_callable_on_runner(
    DeviceRunnerBase *runner, int32_t callable_id, const void *callable, bool *needs_aicpu_register
) {
    *needs_aicpu_register = false;
    CallableArtifacts artifacts;
    auto chip_buffer_guard = RAIIScopeGuard([runner, &artifacts]() {
        if (artifacts.chip_buffer_hash != 0) {
            runner->release_chip_callable_buffer(artifacts.chip_buffer_hash);
        }
    });
    const HostApi host_api(runner, 0, 0, 0, &g_host_api_ops);
    int rc = register_callable_impl(reinterpret_cast<const ChipCallable *>(callable), &host_api, &artifacts);
    if (rc != 0) return rc;

    auto host_dlopen_guard = RAIIScopeGuard([&artifacts]() {
        if (artifacts.host_dlopen_handle != nullptr) {
            dlclose(artifacts.host_dlopen_handle);
        }
    });

    // hbg's register_callable_impl populates host_dlopen_handle; trb's leaves
    // it null and fills orch_so_data + func_name/config_name.
    if (artifacts.host_dlopen_handle != nullptr) {
        rc = runner->record_host_orch_callable(
            callable_id, artifacts.chip_buffer_hash, artifacts.aicore_image_hash, artifacts.host_dlopen_handle,
            artifacts.host_orch_func_ptr, std::move(artifacts.signature)
        );
        if (rc != 0) return rc;
        host_dlopen_guard.dismiss();
        chip_buffer_guard.dismiss();
        return 0;
    }

    rc = runner->record_device_orch_callable(
        callable_id, artifacts.chip_buffer_hash, artifacts.aicore_image_hash, artifacts.chip_buffer_dev,
        artifacts.orch_so_data, artifacts.orch_so_size, artifacts.func_name.c_str(), artifacts.config_name.c_str(),
        std::move(artifacts.signature)
    );
    if (rc != 0) return rc;
    chip_buffer_guard.dismiss();
    *needs_aicpu_register = true;
    return 0;
}

static int enter_kernel_callable_preparation(DeviceRunnerBase *runner, const char *entry) {
    if (!runner->execution_mode_latch().is_kernel()) {
        LOG_ERROR("%s: no live kernel context on this device context", entry);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    if (!runner->kernel_execution_state().accepts_dispatch()) {
        LOG_ERROR("%s: the kernel context no longer accepts preparation", entry);
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    return runner->enter_run_thread();
}

// The image is validated and the caller's borrowed context is current.
static int prepare_kernel_callable_on_runner(
    DeviceRunnerBase *runner, int32_t callable_id, const void *callable, const char *entry
) {
    // prepare_kernel_callable's AICPU registration self-skips a callable
    // whose orchestration was resolved host-side, so the flag it reports
    // adds nothing here.
    bool needs_aicpu_register = false;
    int rc = record_callable_on_runner(runner, callable_id, callable, &needs_aicpu_register);
    if (rc != 0) return rc;

    rc = runner->prepare_kernel_callable(callable_id);
    if (rc != 0) {
        // Releasing the registration frees the device buffer holding the
        // orchestration SO. That is only safe when preparation failed
        // before anything on the device could read it: a registration whose
        // wait failed or timed out leaves an AICPU task whose completion is
        // not established, and poisons the context to say so. Keep the
        // callable owned in that case — it is released at close, once the
        // caller has established quiescence.
        if (runner->kernel_execution_state().accepts_dispatch()) {
            runner->unregister_callable(callable_id);
        } else {
            LOG_ERROR(
                "%s: retaining callable_id=%d — the context was poisoned while device work on its image may still "
                "be outstanding",
                entry, callable_id
            );
        }
        return rc;
    }
    return 0;
}

// The caller holds callable_registration_mutex().
static int
prepare_kernel_callable_locked(DeviceRunnerBase *runner, int32_t callable_id, const void *callable, const char *entry) {
    try {
        if (!runner->fresh_callable_addition_allowed()) {
            LOG_ERROR("%s: native run must be finalized before mutating the callable registry", entry);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        int rc = enter_kernel_callable_preparation(runner, entry);
        if (rc != 0) return rc;
        if (runner->has_callable(callable_id)) {
            LOG_ERROR("%s: callable_id=%d is already registered; unregister it before reuse", entry, callable_id);
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        return prepare_kernel_callable_on_runner(runner, callable_id, callable, entry);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

// The caller holds callable_registration_mutex().
static int
register_callable_locked(DeviceContextHandle ctx, int32_t callable_id, const void *callable, const char *entry) {
    if (ctx == NULL || callable == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    if (!runner->fresh_callable_addition_allowed()) {
        LOG_ERROR("%s: native run must be finalized before mutating the callable registry", entry);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (runner->has_callable(callable_id)) {
        LOG_ERROR("%s: callable_id=%d is already registered; unregister it before reuse", entry, callable_id);
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }

    try {
        int rc = runner->ensure_device_initialized();
        if (rc != 0) return rc;

        bool needs_aicpu_register = false;
        rc = record_callable_on_runner(runner, callable_id, callable, &needs_aicpu_register);
        if (rc != 0) return rc;
        if (needs_aicpu_register) {
            rc = runner->launch_device_register(callable_id);
            if (rc != 0) {
                if (!runner->retains_failed_callable_release() || runner->kernel_execution_state().accepts_dispatch()) {
                    runner->unregister_callable(callable_id);
                }
                return rc;
            }
        }
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

static int register_callable_auto_id(
    DeviceContextHandle ctx, const void *callable, size_t callable_size, int32_t *out_callable_id, const char *entry
) {
    if (out_callable_id == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    *out_callable_id = -1;
    int rc = validate_kernel_prepare_callable_args(ctx, 0, callable, callable_size);
    if (rc != 0) return rc;
    rc = validate_kernel_callable_image(callable, callable_size);
    if (rc != 0) return rc;
    auto *runner = static_cast<DeviceRunnerBase *>(ctx);
    const bool kernel = runner->execution_mode_latch().is_kernel();
    try {
        std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
        if (!runner->fresh_callable_addition_allowed()) {
            LOG_ERROR("%s: native run must be finalized before mutating the callable registry", entry);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (!kernel && !runner->program_initialized()) {
            LOG_ERROR("%s: callable registration requires an initialized PROGRAM context", entry);
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        // Check the kernel context before scanning so a full table cannot mask
        // a non-accepting context as capacity exhaustion. enter_run_thread()
        // is idempotent; the per-ID helper re-enters for the legacy entry.
        if (kernel) {
            rc = enter_kernel_callable_preparation(runner, entry);
            if (rc != 0) return rc;
        }
        for (int32_t id = 0; id < MAX_REGISTERED_CALLABLE_IDS; ++id) {
            if (runner->has_callable(id)) continue;
            rc = kernel ? prepare_kernel_callable_locked(runner, id, callable, entry) :
                          register_callable_locked(ctx, id, callable, entry);
            if (rc == 0) *out_callable_id = id;
            return rc;
        }
        LOG_ERROR(
            "%s: callable ID capacity exhausted (slots=%d, device=%d, mode=%s)", entry, MAX_REGISTERED_CALLABLE_IDS,
            runner->device_id(), kernel ? "kernel" : "program"
        );
        return PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_register_callable_v2(
    DeviceContextHandle ctx, const void *callable, size_t callable_size, int32_t *out_callable_id
) {
    return register_callable_auto_id(ctx, callable, callable_size, out_callable_id, "simpler_register_callable_v2");
}

int simpler_register_callable(DeviceContextHandle ctx, int32_t callable_id, const void *callable) {
    if (ctx == NULL || callable == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    auto *runner = static_cast<DeviceRunnerBase *>(ctx);
    std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
    return register_callable_locked(ctx, callable_id, callable, "simpler_register_callable");
}

// Emit device-domain trace markers for the AICPU phases. RunWall (the whole
// on-NPU wall, i.e. the former RunTiming.device_wall) is emitted at depth 2
// under runner_run; its preamble/so_load/graph_build/post_orch subdivisions are
// emitted at depth 3 beneath it. Phases never stamped (0 ns) are skipped.
// Capture and emission share one gate, so a gated-off run performs no transfers
// for markers that cannot reach the log.
static void emit_device_phase_markers(DeviceRunnerBase *runner, uint32_t pipeline_slot) {
    if (!device_phase_capture_enabled()) return;
    // One read of this run's own record: every field below belongs to the run
    // that owned `pipeline_slot`, not to whatever the runner is doing now.
    const DeviceRunnerBase::DeviceRunTiming &timing = runner->device_run_timing(pipeline_slot);
    if (timing.aicore_wall_ns != 0) {
        char attrs[192];
        std::snprintf(
            attrs, sizeof(attrs),
            "clk=dev clock_source=aicore aicore_start_cycle=%llu aicore_end_cycle=%llu aicore_cnt_hz=%llu",
            static_cast<unsigned long long>(timing.aicore_start_cycle),
            static_cast<unsigned long long>(timing.aicore_end_cycle), static_cast<unsigned long long>(timing.sys_cnt_hz)
        );
        STRACE_DEV_SPAN_AT_A(
            "chip.run.runner_run.aicore_wall", 0, static_cast<long long>(timing.aicore_wall_ns), 2, attrs
        );
    }
    const uint64_t run_wall_ns = timing.phase_ns[static_cast<int>(AicpuPhase::RunWall)];
    if (run_wall_ns != 0) {
        // `ts` stays 0: it is this run's device-clock origin, and the sub-phases
        // below are positioned against it, so containment would invert if this
        // bracket moved to an absolute instant. The raw RunWall bounds ride
        // alongside as attributes instead, because only an absolute tick is
        // comparable between two runs — the interval between run N's device end
        // and run N+1's device start is
        // `dev_start_cycle(N+1) - dev_end_cycle(N)`, differenced as integers and
        // converted with `dev_cnt_hz` afterwards.
        char dev_attrs[160];
        const int written = std::snprintf(
            dev_attrs, sizeof(dev_attrs), "clk=dev dev_id=%d dev_start_cycle=%llu dev_end_cycle=%llu dev_cnt_hz=%llu",
            timing.device_id, static_cast<unsigned long long>(timing.run_wall_start_cycles),
            static_cast<unsigned long long>(timing.run_wall_end_cycles),
            static_cast<unsigned long long>(timing.sys_cnt_hz)
        );
        if (written > 0 && static_cast<size_t>(written) < sizeof(dev_attrs)) {
            STRACE_DEV_SPAN_AT_A(
                "chip.run.runner_run.device_wall", 0, static_cast<long long>(run_wall_ns), 2, dev_attrs
            );
        } else {
            STRACE_DEV_SPAN_AT("chip.run.runner_run.device_wall", 0, static_cast<long long>(run_wall_ns), 2);
        }
    }
    struct PhaseName {
        AicpuPhase phase;
        const char *name;
    };
    static const PhaseName kPhases[] = {
        {AicpuPhase::Preamble, "chip.run.runner_run.device_wall.preamble"},
        {AicpuPhase::SoLoad, "chip.run.runner_run.device_wall.so_load"},
        {AicpuPhase::GraphBuild, "chip.run.runner_run.device_wall.graph_build"},
        {AicpuPhase::ConfigValidate, "chip.run.runner_run.device_wall.config_validate"},
        {AicpuPhase::ArenaWire, "chip.run.runner_run.device_wall.arena_wire"},
        {AicpuPhase::SmReset, "chip.run.runner_run.device_wall.sm_reset"},
        {AicpuPhase::PostOrch, "chip.run.runner_run.device_wall.post_orch"},
        {AicpuPhase::OrchWindow, "chip.run.runner_run.device_wall.orch"},
        {AicpuPhase::SchedWindow, "chip.run.runner_run.device_wall.sched"},
    };
    // RunWall is emitted above as device_wall; every other phase is in the table.
    static_assert(
        sizeof(kPhases) / sizeof(kPhases[0]) == NUM_AICPU_PHASES - 1,
        "kPhases[] must list every AicpuPhase except RunWall — add the new phase here"
    );
    for (const auto &p : kPhases) {
        const uint64_t ns = timing.phase_ns[static_cast<int>(p.phase)];
        if (ns != 0) {
            STRACE_DEV_SPAN_AT(
                p.name, static_cast<long long>(timing.phase_start_ns[static_cast<int>(p.phase)]),
                static_cast<long long>(ns), 3
            );
        }
    }

    // Selective task-timing slots: one span per complete slot, start = dispatch
    // and duration = finish - dispatch, both on the phase timeline so cross-slot
    // intervals (e.g. finish(slot_1) - dispatch(slot_0)) stay recoverable.
    // Untagged / incomplete slots read back 0/0 and are skipped.
    static const char *const kTaskSlotNames[NUM_TASK_TIMING_SLOTS] = {
        "chip.run.runner_run.device_wall.task_slot_0",  "chip.run.runner_run.device_wall.task_slot_1",
        "chip.run.runner_run.device_wall.task_slot_2",  "chip.run.runner_run.device_wall.task_slot_3",
        "chip.run.runner_run.device_wall.task_slot_4",  "chip.run.runner_run.device_wall.task_slot_5",
        "chip.run.runner_run.device_wall.task_slot_6",  "chip.run.runner_run.device_wall.task_slot_7",
        "chip.run.runner_run.device_wall.task_slot_8",  "chip.run.runner_run.device_wall.task_slot_9",
        "chip.run.runner_run.device_wall.task_slot_10", "chip.run.runner_run.device_wall.task_slot_11",
        "chip.run.runner_run.device_wall.task_slot_12", "chip.run.runner_run.device_wall.task_slot_13",
        "chip.run.runner_run.device_wall.task_slot_14", "chip.run.runner_run.device_wall.task_slot_15",
    };
    for (int s = 0; s < NUM_TASK_TIMING_SLOTS; ++s) {
        const uint64_t dispatch_ns = timing.task_slot_dispatch_ns[s];
        const uint64_t finish_ns = timing.task_slot_finish_ns[s];
        if (finish_ns > dispatch_ns) {
            STRACE_DEV_SPAN_AT(
                kTaskSlotNames[s], static_cast<long long>(dispatch_ns), static_cast<long long>(finish_ns - dispatch_ns),
                3
            );
        }
    }
}

static OnboardNativeRunContext *
native_run_context(DeviceContextHandle ctx, RuntimeHandle runtime, const char *operation) {
    if (ctx == nullptr || runtime == nullptr) return nullptr;
    auto *runner = static_cast<DeviceRunnerBase *>(ctx);
    if (!runner->owns_native_run_observation(runtime)) return nullptr;
    uint64_t magic = 0;
    std::memcpy(&magic, runtime, sizeof(magic));
    if (magic != OnboardNativeRunContext::kMagic) {
        LOG_ERROR("%s: runtime does not contain a prepared native run", operation);
        return nullptr;
    }
    auto *state = static_cast<OnboardNativeRunContext *>(runtime);
    if (state->runner != static_cast<DeviceRunnerBase *>(ctx)) {
        LOG_ERROR("%s: prepared run belongs to a different device context", operation);
        return nullptr;
    }
    return state;
}

// Physical polling can record an SDK error before it can prove chip stop.
static RunVerdict observed_run_verdict(const OnboardNativeRunContext &state) noexcept {
    RunVerdict result = state.verdict;
    const auto *prepared =
        state.active_execution ? state.active_execution->prepared.get() : state.prepared_execution.get();
    if (prepared == nullptr) return result;
    if (const auto stream = state.runner->published_stream_verdict(*prepared)) {
        if (*stream != 0) result.record_error(*stream, VerdictOrigin::ExecutionStream);
        else result.record_stream_clean();
    }
    return result;
}

static OnboardNativeRunContext *begin_run_operation(DeviceContextHandle ctx, RuntimeHandle runtime, const char *name) {
    auto *state = native_run_context(ctx, runtime, name);
    if (state != nullptr) {
        state->context_refusal_code = 0;
        state->verdict = observed_run_verdict(*state);
    }
    return state;
}

static int enter_run_thread(OnboardNativeRunContext &state) {
    state.context_refusal_code = state.runner->enter_run_thread();
    return state.context_refusal_code;
}

/**
 * Publish one run's passive device-boundary times onto the host trace.
 *
 * A sibling of the device-wall span, on its own attribute budget and under the same non-diagnostic
 * capture gate, because it answers the question that wall cannot: the wall brackets
 * `aicpu_execute`, which returns at the AICore handshake, while `WholeOperatorEnd` is taken behind
 * the wait on this run's own AICore boundary and so is an instant at which its AICore kernel had
 * returned.
 *
 * Both values are `aclrtEventGetTimestamp` readings — "syscnt when event recorded", the device's
 * own counter — so a successor's `aic_start` is comparable with its predecessor's `wo_end` for
 * exactly the reason two runs' device walls are comparable: one free-running chip counter, never
 * reset per run. `ts_hz` is carried so a reader converts with the platform's own normalization
 * rather than assuming one, and so that a reader can see the quantum it is comparing at.
 *
 * A position that is unavailable is emitted as `*_rc=<why>` with no time. Nothing is emitted as a
 * time it does not have, so a reader cannot take an absence or an error for an ordering — and the
 * line is emitted for every launched run, including one at depth one whose whole-operator marker
 * was never recorded, so an absence is visible rather than silent.
 */
static void emit_device_boundary_marks(OnboardNativeRunContext *state) {
    if (!device_phase_capture_enabled()) return;
    const RunBoundaryMarks::Mark start =
        state->runner->run_boundary_mark(RunBoundaryMarks::Position::AicoreStart, state->identity());
    const RunBoundaryMarks::Mark end =
        state->runner->run_boundary_mark(RunBoundaryMarks::Position::WholeOperatorEnd, state->identity());
    char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
    (void)std::snprintf(
        attrs, sizeof(attrs), "clk=host dev_id=%d aic_start=%llu aic_rc=%d wo_end=%llu wo_rc=%d ts_hz=%llu",
        state->runner->device_id(), static_cast<unsigned long long>(start.available ? start.timestamp : 0), start.rc,
        static_cast<unsigned long long>(end.available ? end.timestamp : 0), end.rc,
        static_cast<unsigned long long>(PLATFORM_ACL_EVENT_TIMESTAMP_FREQ_HZ)
    );
    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);
    STRACE_HOST_SPAN_AT_A("chip.run.runner_run.device_boundaries", STRACE_NOW_NS(), 0, 2, attrs);
}

static void
emit_native_run_host_wall(uint64_t trace_inv, uint64_t trace_hid, long long trace_start_ns, const char *trace_attrs) {
    const long long end_ns = STRACE_NOW_NS();
    STRACE_CONTEXT(trace_inv, trace_hid, 0);
    STRACE_HOST_SPAN_AT_A("chip.run", trace_start_ns, end_ns - trace_start_ns, 0, trace_attrs);
}

static void emit_native_run_runner_wall(OnboardNativeRunContext *state) {
    if (state->runner_trace_start_ns == 0) return;
    const long long end_ns = STRACE_NOW_NS();
    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);
    STRACE_HOST_SPAN_AT("chip.run.runner_run", state->runner_trace_start_ns, end_ns - state->runner_trace_start_ns, 1);
    state->runner_trace_start_ns = 0;
}

int supports_concurrent_native_prepare_ctx(DeviceContextHandle ctx) {
    return ctx != nullptr ? concurrent_native_prepare_supported_impl() : PTO_NATIVE_PREPARE_UNAVAILABLE;
}

/**
 * Assemble what both of this run's evidence channels observed, without asking
 * the device anything.
 *
 * The boundary half is the observation the run's own drain or poll retained,
 * not a fresh poll: by the time this runs, that drain's cleanup has retired the
 * fence's arming, so a poll would answer `Error` about the fence rather than
 * about the run. The record half is the cached copy `read_device_run_result`
 * already took, with its read status, so a failed copy stays distinguishable
 * from a read never attempted. Neither half asks the device anything.
 */
static RunOutcomeEvidence collect_run_evidence(const OnboardNativeRunContext *state) {
    RunOutcomeEvidence evidence;
    evidence.boundaries = state->last_use_proved ? RunCompletionFence::Completion::Complete :
                                                   state->runner->observed_run_boundaries(state->identity());
    evidence.record_read =
        state->runner->device_run_result_read_status(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
    evidence.terminal =
        state->runner->device_run_terminal(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
    return evidence;
}

/**
 * Report a cached record's disagreement with the explicit stream observation.
 * Missing diagnostic evidence supplies no alternative verdict. This function
 * never changes execution_rc and never reads the device.
 */
static void report_terminal_disagreement(const OnboardNativeRunContext *state, int execution_rc) {
    const RunExecutionOutcome outcome = decide_run_execution(collect_run_evidence(state));
    switch (outcome.state) {
    case RunExecutionState::Succeeded:
        if (execution_rc != 0) {
            LOG_ERROR(
                "run terminal disagreement: the record decides success, execution reported %d (%s)", execution_rc,
                state->trace_attrs
            );
        }
        break;
    case RunExecutionState::Failed:
        if (execution_rc == 0) {
            LOG_ERROR(
                "run terminal disagreement: the record decides failure code %d (source %u), execution reported "
                "success (%s)",
                outcome.code, static_cast<unsigned>(outcome.source), state->trace_attrs
            );
        }
        break;
    case RunExecutionState::Pending:
    case RunExecutionState::Undecided:
        LOG_INFO(
            "run outcome %s: %s; execution reported %d (%s)", run_execution_state_name(outcome.state),
            outcome.reason != nullptr ? outcome.reason : "no reason given", execution_rc, state->trace_attrs
        );
        break;
    }
}

/**
 * Report one workspace fact for this run, at the boundary that produced it.
 *
 * A fact is never derived from a phase word or from the code a caller will
 * receive: this is called where the fact became true, and only there.
 */
static void note_workspace_fact(OnboardNativeRunContext *state, WorkspaceManager::RunFact fact) {
    if (state == nullptr || state->runner == nullptr) return;
    state->runner->note_workspace_run_fact(state->identity(), fact);
}

static void quarantine_undrained_run(DeviceRunnerBase &runner, int rc) noexcept {
    try {
        runner.mark_device_unusable(rc);
    } catch (...) {}
}

/**
 * Whether the loaded runtime declares its pooled arena regions per run.
 *
 * The declaration is what makes a per-slot bank meaningful: a `DELIVERED`
 * arena at a depth above one has one copy per run and every slot selects its
 * own, while a shared one has a single copy every slot selects. So this is the
 * statement a selected bank must agree with, read from the contract the loaded
 * runtime publishes rather than from any copy of it.
 */
static const PipelineResource *declared_arena_resource(const PipelineContract *contract) {
    if (contract == nullptr) return nullptr;
    // The pooled heap has its own lease. Check the bank selected for the
    // remaining arena storage when the heap is supplied by that pool.
    const PipelineResource *arena = find_pipeline_resource(*contract, PTO_PIPELINE_GM_HEAP);
    if (arena != nullptr && arena->resource_class == PTO_PIPELINE_POOLED_SCRATCH) arena = nullptr;
    if (arena == nullptr) {
        arena = find_pipeline_resource(*contract, PTO_PIPELINE_GM_SM);
        if (arena != nullptr && arena->resource_class == PTO_PIPELINE_POOLED_SCRATCH) arena = nullptr;
    }
    if (arena == nullptr) arena = find_pipeline_resource(*contract, PTO_PIPELINE_RUNTIME_IMAGE);
    return arena;
}

static bool declares_per_run_arena() {
    const PipelineContract *contract = get_pipeline_contract();
    const PipelineResource *arena = declared_arena_resource(contract);
    if (arena == nullptr) return false;
    return pipeline_resource_copy_count(*contract, *arena) > 1;
}

/**
 * The contract that governs this preparation.
 *
 * Kernel mode has its own declaration for resource-set capacity and layout;
 * shared heap lifetime is carried by each preparation's lease in either mode.
 */
static PipelineContract active_pipeline_contract(DeviceRunnerBase &runner, const CallConfig &config) {
    if (runner.execution_mode_latch().is_kernel()) {
        PipelineContract kernel{};
        if (build_kernel_pipeline_contract_impl(&config, &kernel) == 0) return kernel;
    }
    const PipelineContract *program = get_pipeline_contract();
    return program != nullptr ? *program : PipelineContract{};
}

/**
 * What storage each live run's arena bank resolves to, at the one gate where a
 * successor prepares beside an executing predecessor.
 *
 * Two runs reach each other's pooled regions only if the bank their slot lease
 * selects resolves to the same storage, so this records what that selection
 * actually produced: the depth and arena classes the loaded runtime *declares*,
 * each live run's slot and the bank *selected* for it, and the committed heap
 * and runtime-image bases those banks name. Declared and selected are separate
 * fields because the selection reads the contract a worker latched, which is
 * what makes a differently-loaded contract distinguishable from a bank that was
 * recorded wrongly. A base reads 0 while its bank is uncommitted, which is not
 * an address — two zeros are two absences and establish no alias.
 *
 * The reservation table and the claim order are copied under the one mutex that
 * guards them and formatted afterwards; the arena lookups take no such lock and
 * allocate nothing. Nothing here changes what is admitted.
 */
static void emit_overlap_storage_marks(OnboardNativeRunContext *state, bool shares_arena_bank) {
    if (!simpler::host_trace::enabled() || state == nullptr || state->runner == nullptr) return;
    DeviceRunnerBase *runner = state->runner;
    // Sized to the grant, so the snapshot covers every set a run could hold.
    std::vector<DeviceRunnerBase::NativeRunReservationRow> rows(runner->run_resource_grant());
    const size_t live = runner->snapshot_native_run_reservations(rows.data(), rows.size());

    const PipelineContract *contract = get_pipeline_contract();
    const PipelineResource *heap =
        contract == nullptr ? nullptr : find_pipeline_resource(*contract, PTO_PIPELINE_GM_HEAP);
    const PipelineResource *image =
        contract == nullptr ? nullptr : find_pipeline_resource(*contract, PTO_PIPELINE_RUNTIME_IMAGE);

    char attrs[512];
    int at = std::snprintf(
        attrs, sizeof(attrs), "shares=%d decl_depth=%u heap_class=%d image_class=%d live=%zu",
        shares_arena_bank ? 1 : 0, contract == nullptr ? 0u : contract->pipeline_depth,
        heap == nullptr ? -1 : static_cast<int>(heap->resource_class),
        image == nullptr ? -1 : static_cast<int>(image->resource_class), live
    );
    for (size_t i = 0; i < live && at > 0 && static_cast<size_t>(at) < sizeof(attrs); ++i) {
        const bool pooled_heap = heap != nullptr && heap->resource_class == PTO_PIPELINE_POOLED_SCRATCH;
        const void *heap_base = pooled_heap ? runner->prepared_heap_base(rows[i].pipeline_slot, rows[i].run_epoch) :
                                              runner->acquire_pooled_gm_heap(rows[i].arena_bank);
        const void *image_base = runner->acquire_pooled_runtime_arena(rows[i].arena_bank);
        const int written = std::snprintf(
            attrs + at, sizeof(attrs) - static_cast<size_t>(at),
            " r%zu=%s/slot%u/bank%u/epoch%llu/heap0x%llx/img0x%llx", i,
            rows[i].owner == static_cast<const void *>(state) ? "self" : "peer", rows[i].pipeline_slot,
            rows[i].arena_bank, static_cast<unsigned long long>(rows[i].run_epoch),
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(heap_base)),
            static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(image_base))
        );
        if (written <= 0) break;
        at += written;
    }
    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);
    STRACE_HOST_SPAN_AT_A("chip.run.bind.overlap", STRACE_NOW_NS(), 0, 1, attrs);
}

static int cleanup_failed_prepare(
    OnboardNativeRunContext *state, int execution_rc, bool thread_attached, int result_release_rc = 0
);

/**
 * Stand a prepare down without ending its run, because the resources it still
 * needs are held by a consumer this context will finish.
 *
 * Deliberately not `cleanup_failed_prepare`: that path reports
 * `NoDeviceSubmission`, `CopybackReturned` and `BindingsReleased`, which
 * together retire the epoch and drop every reference it holds — correct for a
 * run that is over, and wrong for one that is going to continue, whose saved
 * plan and input staging are exactly what the retry needs. So no run fact is
 * reported here and the bindings this bind recorded are kept.
 *
 * What is given up is what another plan could otherwise not have: the execution
 * claim and the native-run reservation. The growth permission stays with the
 * waiting plan, since it is still the context's one outstanding grower.
 */
static int park_prepare(OnboardNativeRunContext *state, int wait_rc) {
    const int result_rc =
        state->runner->release_device_run_result(state->descriptor.pipeline_slot, state->descriptor.run_epoch, true);
    if (result_rc != 0) return cleanup_failed_prepare(state, result_rc, true, result_rc);
    const uint64_t trace_inv = state->trace_inv;
    const uint64_t trace_hid = state->trace_hid;
    const long long trace_start_ns = state->trace_start_ns;
    char trace_attrs[sizeof(state->trace_attrs)];
    std::memcpy(trace_attrs, state->trace_attrs, sizeof(trace_attrs));
    // What this attempt took under its own identity goes back, because the
    // attempt that continues this plan takes its own. The plan itself, the
    // consumers it is waiting for and its growth permission all stay.
    state->runner->release_plan_epoch_refs(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
    if (state->prepared_execution != nullptr) {
        try {
            state->runner->abandon_prepared_execution(*state->prepared_execution);
        } catch (...) {
            // The wait is still the outcome: this run has reached no device
            // work, and the caller's retry re-derives whatever this abandons.
        }
    }
    if (state->runner_resources_owned) {
        try {
            (void)state->runner->abandon_native_run_resources(state->descriptor.pipeline_slot);
        } catch (...) {}
        state->runner_resources_owned = false;
    }
    if (state->runner_claimed) {
        state->runner->release_native_run(state);
        state->runner_claimed = false;
    }
    if (state->runner_reserved) {
        state->runner->release_native_run_reservation(state);
        state->runner_reserved = false;
    }
    state->runner->release_native_run_observation(state);
    state->host_api.urma.retire_queues();
    destroy_native_run_context(state);
    emit_native_run_host_wall(trace_inv, trace_hid, trace_start_ns, trace_attrs);
    return wait_rc;
}

/** Whether this code asks the caller to keep the run and try again later. */
static bool is_resource_wait(int rc) { return rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT; }

static int
cleanup_failed_prepare(OnboardNativeRunContext *state, int execution_rc, bool thread_attached, int result_release_rc) {
    DeviceRunnerBase *const runner = state->runner;
    const uint64_t run_epoch = state->descriptor.run_epoch;
    const uint64_t trace_inv = state->trace_inv;
    const uint64_t trace_hid = state->trace_hid;
    const long long trace_start_ns = state->trace_start_ns;
    char trace_attrs[sizeof(state->trace_attrs)];
    std::memcpy(trace_attrs, state->trace_attrs, sizeof(trace_attrs));
    // A prepare that failed produced no device work, so there is no status to
    // read and nothing written to copy back. Whatever bindings its bind got as
    // far as recording are this attempt's, and end with it.
    int validation_rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        validation_rc = release_run_bindings_impl(state->runtime.get(), &state->host_api);
    } catch (...) {
        validation_rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    // A prepare that failed reached no launch transaction, so it owns no device
    // work. Its host borrowers are only proven gone when the release above both
    // returned and succeeded — a throw or a non-zero code leaves them unproven,
    // which is what keeps this run's blocks out of reuse.
    note_workspace_fact(state, WorkspaceManager::RunFact::NoDeviceSubmission);
    note_workspace_fact(state, WorkspaceManager::RunFact::CopybackReturned);
    if (validation_rc == 0) note_workspace_fact(state, WorkspaceManager::RunFact::BindingsReleased);
    int resources_rc = 0;
    if (state->prepared_execution != nullptr) {
        try {
            state->runner->abandon_prepared_execution(*state->prepared_execution);
        } catch (...) {
            resources_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    if (state->runner_resources_owned) {
        try {
            int abandon_rc = state->runner->abandon_native_run_resources(state->descriptor.pipeline_slot);
            if (resources_rc == 0) resources_rc = abandon_rc;
        } catch (...) {
            resources_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
        state->runner_resources_owned = false;
    }
    // Before the slot becomes reusable, for the same reason as in
    // simpler_finalize_run: a successor claiming this slot records against it,
    // and this run's terminal fact must land while the slot is still its own.
    // Failed attachment leaves unreferenced backing for a later attached
    // boundary. Only this call's successful thread attachment and checked
    // cleanup permit reclamation below; unconfirmed frees remain owned and
    // are not retried by ordinary reclamation.
    //
    // A prepare that failed ends its run, so it ends that run's plan too: the
    // wait set it captured and the growth permission it holds belong to this
    // submission, and leaving them would hand the slot's next occupant a set of
    // consumers it never named and a permission it never took. The facts
    // reported above retire this epoch and release its references, so this only
    // has to settle the plan itself.
    note_workspace_fact(state, WorkspaceManager::RunFact::ContextDestroyed);
    if (state->runner_claimed) {
        state->runner->release_native_run(state);
        state->runner_claimed = false;
    }
    // Abort requires proof that this epoch no longer owns a native context.
    // Removing that context precedes settling the retained host plan, including
    // failures between bind and publication. The reservation still prevents
    // another run taking this slot until its plan has been settled.
    const int abort_rc = state->runner->abort_run_plan(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
    if (resources_rc == 0) resources_rc = abort_rc;
    if (state->runner_reserved) {
        state->runner->release_native_run_reservation(state);
        state->runner_reserved = false;
    }
    if (result_release_rc == 0)
        result_release_rc = runner->release_device_run_result(state->descriptor.pipeline_slot, run_epoch, true);
    if (resources_rc == 0) resources_rc = result_release_rc;
    state->runner->release_native_run_observation(state);
    state->host_api.urma.retire_queues();
    destroy_native_run_context(state);
    int reclaim_rc = 0;
    if (thread_attached && validation_rc == 0 && resources_rc == 0) {
        try {
            reclaim_rc = runner->reclaim_workspace_obsolete();
        } catch (...) {
            reclaim_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    emit_native_run_host_wall(trace_inv, trace_hid, trace_start_ns, trace_attrs);
    if (validation_rc != 0) return validation_rc;
    if (resources_rc != 0) return resources_rc;
    publish_released_preparation(state, run_epoch);
    return execution_rc != 0 ? execution_rc : reclaim_rc;
}

static int acquire_urma_run(OnboardNativeRunContext &state, const void *args) {
    auto *runner = state.runner;
    if (runner == nullptr || args == nullptr || acquire_hbg_urma_run == nullptr) return 0;
    const auto &call = *static_cast<const ChipStorageTaskArgs *>(args);
    if (call.scalar_count() <= 0) return 0;
    const auto generation = runner->device_health().generation();
    auto &urma = state.host_api.urma;
    const int rc = runner->urma_comm_context()->acquire([&](void *comm) {
        return acquire_hbg_urma_run(comm, call.scalar_data(), call.scalar_count(), &urma);
    });
    if (rc != 0 || urma.domains.empty()) return rc;
    urma.launch_permission =
        runner->acquire_urma_launch_permission(generation, urma.stopped_scan ? urma.stopped_scan->thread : nullptr);
    return urma.launch_permission.expired() ? PTO_RUNTIME_ERR_INVALID_STATE : 0;
}

static int prepare_native_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor, bool independent_preparation
) {
    // One prepare owns this module's thread-local workspace and diagnostic
    // transaction until its cleanup returns, including across host callbacks.
    struct PrepareThreadKey {
        pthread_key_t key{};
        int rc{pthread_key_create(&key, nullptr)};
        ~PrepareThreadKey() {
            if (rc == 0) pthread_key_delete(key);
        }
    };
    static PrepareThreadKey thread_key;
    if (thread_key.rc != 0) return PTO_RUNTIME_ERR_INTERNAL;
    if (pthread_getspecific(thread_key.key) != nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (pthread_setspecific(thread_key.key, &thread_key) != 0) return PTO_RUNTIME_ERR_INTERNAL;
    const auto prepare_scope = RAIIScopeGuard([] {
        if (pthread_setspecific(thread_key.key, nullptr) != 0) {
            LOG_ERROR("simpler_prepare_run: could not release this thread's prepare ownership");
        }
    });
    if (ctx == nullptr || runtime == nullptr || config == nullptr || descriptor == nullptr)
        return PTO_RUNTIME_ERR_INTERNAL;
    // Against the grant this context was given, not a compile-time width: a set
    // exists because this context was granted it, so a slot past the grant names
    // no resource here rather than one that happens to be laid out.
    const size_t granted_sets = static_cast<DeviceRunnerBase *>(ctx)->run_resource_grant();
    if (descriptor->pipeline_slot >= granted_sets || descriptor->arena_bank >= granted_sets) {
        LOG_ERROR(
            "simpler_prepare_run: descriptor selects slot=%u bank=%u outside [0, %zu)", descriptor->pipeline_slot,
            descriptor->arena_bank, granted_sets
        );
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (reinterpret_cast<uintptr_t>(runtime) % alignof(OnboardNativeRunContext) != 0) {
        LOG_ERROR("simpler_prepare_run: runtime storage does not satisfy get_runtime_alignment()");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    const int context_rc = runner->validate_current_context();
    if (context_rc != 0) return context_rc;
    if (runner->execution_mode_latch().is_kernel()) {
        if (!runner->kernel_execution_state().accepts_dispatch()) return PTO_RUNTIME_ERR_INVALID_STATE;
        const int args_rc = validate_kernel_run_args(args);
        if (args_rc != 0) {
            LOG_ERROR("simpler_prepare_run: kernel arguments require HOST/NONE or DEVICE/NONE");
            return args_rc;
        }
    }

    if (!runner->has_callable(callable_id)) {
        LOG_ERROR("simpler_prepare_run: callable_id=%d not registered", callable_id);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (independent_preparation) {
        if (!runner->execution_mode_latch().is_kernel()) return PTO_RUNTIME_ERR_UNSUPPORTED;
        const int rc = runner->validate_caller_submission_args(callable_id, args);
        if (rc != 0) return rc;
    }
    if (!runner->accepts_new_run()) {
        LOG_ERROR("simpler_prepare_run: runner is unusable after a prior device failure");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    uint64_t magic = 0;
    std::memcpy(&magic, runtime, sizeof(magic));
    if (magic == OnboardNativeRunContext::kMagic) {
        LOG_ERROR("simpler_prepare_run: runtime already contains a prepared run; finalize it before reuse");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (magic != 0 && magic != kNativeRunPrepareReleasedMagic) {
        LOG_ERROR("simpler_prepare_run: runtime storage was not zero-initialized before its first use");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Placement construction starts with an empty tag even after a failed
    // preparation whose release result has not been consumed by a raw caller.
    if (magic == kNativeRunPrepareReleasedMagic) std::memset(runtime, 0, kNativeRunPrepareReleaseBytes);

    std::optional<DeviceRunnerBase::PrepareWorkspaceScope> workspace_scope;
    std::optional<HostDependencyCaptureScope> capture_scope;
    OnboardNativeRunContext *state = nullptr;
    bool thread_attached = false;
    const uint64_t trace_hid = runner->callable_hash(callable_id);
    const uint64_t trace_inv = STRACE_ALLOC_INV();
    const long long trace_start_ns = STRACE_NOW_NS();
    try {
        workspace_scope.emplace();
        capture_scope.emplace(config->enable_dep_gen != 0);
        // The bank is resolved from this runtime's own declaration before the
        // context is built, so every consumer of it — the reservation, the
        // HostApi the bind receives, `setup_static_arena` — reads one value with
        // one provenance. A descriptor that disagreed is reported and not used.
        NativeRunDescriptor resolved = *descriptor;
        const PipelineContract contract = active_pipeline_contract(*runner, *config);
        const RegionBanks region_banks = pipeline_resource_banks_for_slot(contract, resolved.pipeline_slot);
        resolved.arena_bank = region_banks.image;
        if (resolved.arena_bank != descriptor->arena_bank) {
            LOG_ERROR(
                "simpler_prepare_run: slot %u was given arena bank %u, but this runtime's declaration selects bank "
                "%u for it; using the declared selection",
                resolved.pipeline_slot, descriptor->arena_bank, resolved.arena_bank
            );
        }
        state =
            new (runtime) OnboardNativeRunContext(runner, *config, trace_hid, resolved, &g_host_api_ops, region_banks);
        state->caller_prepared = independent_preparation;
        state->framework_transfer_eligible = args != nullptr && runner->execution_mode_latch().is_kernel() &&
                                             !independent_preparation && !DfxRunConfig::from(*config).diagnostics_any();
        if (state->framework_transfer_eligible) {
            const auto &call_args = *static_cast<const ChipStorageTaskArgs *>(args);
            for (int i = 0; state->framework_transfer_eligible && i < call_args.tensor_count(); ++i) {
                const auto &tensor = call_args.tensor(i);
                state->framework_transfer_eligible =
                    tensor.address_space == AddressSpace::DEVICE && tensor.transfer == TensorTransfer::NONE;
            }
        }

        std::snprintf(
            state->trace_attrs, sizeof(state->trace_attrs),
            "run_id=%llu dispatch_id=%llu slot_id=%u generation=%llu run_epoch=%llu",
            static_cast<unsigned long long>(state->descriptor.run_id),
            static_cast<unsigned long long>(state->descriptor.dispatch_id), state->descriptor.pipeline_slot,
            static_cast<unsigned long long>(state->descriptor.generation),
            static_cast<unsigned long long>(state->descriptor.run_epoch)
        );
        const bool allow_prepared_successor =
            supports_concurrent_native_prepare_ctx(ctx) > PTO_NATIVE_PREPARE_UNAVAILABLE;
        if (!runner->try_reserve_native_run(
                state, state->descriptor.pipeline_slot, state->descriptor.arena_bank, allow_prepared_successor,
                independent_preparation, state->identity()
            )) {
            LOG_ERROR("simpler_prepare_run: native-run admission is occupied (%s)", state->trace_attrs);
            state->runner->release_native_run_observation(state);
            destroy_native_run_context(state);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        state->runner_reserved = true;
        // A retry owns the same slot but receives a fresh attempt identity.
        // Adopt before attach/reclaim/provision/bind can fail; exact-epoch
        // cleanup then settles the saved plan even if bind is never reached.
        runner->adopt_run_plan_attempt(
            state->descriptor.pipeline_slot, state->descriptor.run_epoch,
            !independent_preparation &&
                supports_concurrent_native_prepare_ctx(ctx) == PTO_NATIVE_PREPARE_DEVICE_ADDRESS_ONLY
        );
        // Names the run every workspace request inside this prepare belongs to:
        // the arena commits below and the retained-temp grow record their
        // references against this identity.
        workspace_scope->set_run_identity(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
        const bool overlaps_active_run = allow_prepared_successor && runner->native_run_active();
        state->trace_inv = trace_inv;
        state->trace_start_ns = trace_start_ns;
        if (config->enable_chip_swimlane >= 3) state->clock_log_offset = host_clock_alignment_log_offset();
        STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);

        // Refuse before bind or diagnostic allocation, but only after this
        // attempt owns a validated carrier. Successful cleanup supplies the
        // exact-epoch release proof the worker needs to keep its lane usable.
        if (config->enable_dump_args != 0 && args_dump_capture_supported_impl() == 0) {
            LOG_ERROR(
                "simpler_prepare_run: this runtime has no per-task argument capture, so the requested argument dump "
                "(enable_dump_args=%d) is unavailable rather than empty; nothing was prepared",
                config->enable_dump_args
            );
            return cleanup_failed_prepare(state, PTO_RUNTIME_ERR_UNSUPPORTED, thread_attached);
        }

        int rc = runner->enter_run_thread();
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);
        thread_attached = true;
        // This thread is now proven attached, which is what a device release
        // needs. Obsolete generations left by earlier runs — including a
        // staging a failed prepare abandoned — are released here rather than
        // at the boundary that produced them, because that boundary could not
        // prove attachment.
        //
        // A failure here is this call's only error, and it is reported rather
        // than dropped: a free or an unmap that did not happen is a device
        // fact, and a prepare that returned success would leave the caller
        // with no indication of it at all unless a later growth happened to
        // refuse. The cleanup path releases whatever this prepare had taken.
        const int reclaim_rc = runner->reclaim_workspace_obsolete(
            state->descriptor.pipeline_slot, static_cast<const ChipStorageTaskArgs *>(args)
        );
        if (reclaim_rc != 0) return cleanup_failed_prepare(state, reclaim_rc, thread_attached);
        const int storage_rc = runner->prepare_run_storage(state->descriptor.pipeline_slot);
        if (storage_rc != 0) return cleanup_failed_prepare(state, storage_rc, thread_attached);

        if (overlaps_active_run) {
            // The probe exists to protect a *shared* arena bank, so require it
            // only when this run actually shares one. A runtime whose arena
            // resources are per-run gets its own bank from the slot lease, and
            // `setup_static_arena` only ever touches the bank it is handed — so
            // its successor cannot grow or release the predecessor's regions and
            // has nothing for a probe to rule on. A runtime that shares a bank
            // and never implemented the probe has established nothing, and the
            // default answer says so.
            const bool shares_arena_bank =
                runner->arena_bank_shared_with_other_run(state, state->descriptor.arena_bank);
            emit_overlap_storage_marks(state, shares_arena_bank);
            // A run whose arena is declared per-run must not be holding a bank
            // another live run holds. The declaration and the selection are made
            // by different sides — the runtime declares the resource class, the
            // caller derives the bank from the slot lease — so the two can
            // disagree, and this is the only place that can see both. A
            // disagreement is not a layout a successor may prepare into: its
            // bind rewrites the regions the executing run reads, which produces
            // a wrong result rather than a failure. Refused as incompatible, so
            // the successor prepares after its predecessor's fence.
            if (shares_arena_bank && declares_per_run_arena()) {
                LOG_ERROR(
                    "simpler_prepare_run: slot %u selected arena bank %u, which a live run already holds, while "
                    "this "
                    "runtime declares its arena per run; preparing at depth one after that run's fence (%s)",
                    state->descriptor.pipeline_slot, state->descriptor.arena_bank, state->trace_attrs
                );
                return cleanup_failed_prepare(state, PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE, thread_attached);
            }
            int compatibility_rc = shares_arena_bank ? 0 : 1;
            if (shares_arena_bank) {
                STRACE("chip.run.bind.compatibility");
                compatibility_rc = prepared_run_config_compatible_impl(
                    &state->host_api, config->runtime_env.ring_task_window, config->runtime_env.ring_heap,
                    config->runtime_env.ring_dep_pool
                );
            }
            if (compatibility_rc <= 0) {
                // A miss is normal — the successor keeps its lease and prepares
                // after the predecessor's fence — so it is reported at INFO and
                // kept distinct from a probe that failed to answer at all.
                // Without this the two are indistinguishable from outside: a
                // pipeline that silently never overlaps looks the same whether
                // the runtime_env disagrees or the feature is broken.
                if (compatibility_rc == 0) {
                    LOG_INFO(
                        "simpler_prepare_run: shared-arena layout differs from the active run; preparing at depth "
                        "one "
                        "after its fence (%s)",
                        state->trace_attrs
                    );
                    compatibility_rc = PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE;
                } else {
                    LOG_ERROR(
                        "simpler_prepare_run: prepared-run compatibility probe failed: %d (%s)", compatibility_rc,
                        state->trace_attrs
                    );
                }
                return cleanup_failed_prepare(state, compatibility_rc, thread_attached);
            }
        }

        state->runner_resources_owned = true;
        rc = runner->provision_native_run_resources(state->descriptor.pipeline_slot);
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);

        rc = runner->prepare_launch_shape(*state->runtime, state->config);
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);

        // Latches what a device-context query answers from. Skipped for a
        // successor prepared against an active predecessor, whose configuration
        // is the one that query must keep reporting until it retires.
        if (!overlaps_active_run) runner->apply_call_config(state->config);

        // Host phase events belong to this bind, including when a predecessor
        // is still active and apply_call_config was skipped.
        runner->begin_host_phase_run(state->descriptor.pipeline_slot, DfxRunConfig::from(*config));

        rc = acquire_urma_run(*state, args);
        if (rc == COMM_DOMAIN_ADMISSION_STOPPED)
            rc = overlaps_active_run ? PTO_RUNTIME_ERR_PREPARED_INCOMPATIBLE : PTO_RUNTIME_ERR_INVALID_STATE;
        else if (rc == COMM_DOMAIN_URMA_CONFIG_INVALID) rc = PTO_RUNTIME_ERR_INTERNAL;
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);

        runner->configure_arena_initialization(
            state->descriptor.pipeline_slot, runner->execution_mode_latch().is_latched() &&
                                                 !DfxRunConfig::from(state->config).diagnostics_any() &&
                                                 state->banks.image == 0
        );
        {
            STRACE("chip.run.bind");
            rc = runner->bind_callable_to_runtime(
                *state->runtime, callable_id, &state->host_api, args, state->config.runtime_env.ring_task_window,
                state->config.runtime_env.ring_heap, state->config.runtime_env.ring_dep_pool
            );
        }
        if (rc != 0) {
            // The bind is where both growth points live — this run's inputs and
            // its pooled regions — so it is the one step that can ask to be
            // stood down rather than ended.
            if (is_resource_wait(rc)) return park_prepare(state, rc);
            return cleanup_failed_prepare(state, rc, thread_attached);
        }
        if (set_run_ccu_workspace_impl != nullptr) {
            rc = set_run_ccu_workspace_impl(state->runtime.get(), state->descriptor.ccu_workspace_addr);
            if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);
        } else if (state->descriptor.ccu_workspace_addr != 0) {
            return cleanup_failed_prepare(state, PTO_RUNTIME_ERR_INVALID_ARGUMENT, thread_attached);
        }
        // Bind owns the source image. Snapshot it before the launch transfers
        // it through RTS host input (HBG Kernel) or pinned metadata (Program).
        {
            STRACE("chip.run.publish_image");
            rc = publish_run_image_impl(state->runtime.get(), &state->host_api);
        }
        if (rc != 0) {
            LOG_ERROR("simpler_prepare_run: publishing this run's image failed: %d (%s)", rc, state->trace_attrs);
            return cleanup_failed_prepare(state, rc, thread_attached);
        }
        emit_host_dep_gen_graph(runner, state->config, state->descriptor.run_epoch, state->trace_attrs);
        // This run's own input bytes, into the buffers its bind just named.
        {
            STRACE("chip.run.stage_inputs");
            rc = copy_in_run_inputs_impl(state->runtime.get(), &state->host_api);
        }
        if (rc != 0) {
            LOG_ERROR("simpler_prepare_run: staging this run's inputs failed: %d (%s)", rc, state->trace_attrs);
            return cleanup_failed_prepare(state, rc, thread_attached);
        }
        {
            STRACE("chip.run.prepare_execution");
            rc = runner->prepare_execution(
                *state->runtime, state->config, state->descriptor.pipeline_slot, state->identity(),
                &state->prepared_execution
            );
        }
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);
        rc = runner->retain_prepared_run_resources(*state->prepared_execution, state->banks, callable_id);
        if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);
        // A launch-time property of the run, carried from the descriptor the
        // caller filled: whether it builds the boundary that makes it joinable.
        // Only honoured where the runtime supports being joined at all, so no
        // run constructs an edge the rest of this platform would never use.
        state->prepared_execution->joinable_boundary =
            state->descriptor.joinable_boundary != 0 && joined_native_launch_supported_impl() != 0;
        // The run's own identity, by value, from the descriptor it was prepared
        // with: `prepare_execution` receives only a `NativeRunIdentity`, which
        // carries no `run_id`, so an artifact could not otherwise name the
        // submission that produced it.
        state->prepared_execution->artifact_identity = state->artifact_identity();
        state->runner_resources_owned = false;
        // This slot has now carried a run's resource demand to a complete
        // commit, whether that demand needed new storage or was satisfied by
        // what the slot already had — a run with every argument already on the
        // device and every region covered proves its slot exactly as one that
        // allocated. The grower's permission goes back here, after the last
        // request this prepare can make.
        runner->note_run_resources_proven(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
        if (independent_preparation) {
            rc = runner->prepare_caller_diagnostics(*state->prepared_execution);
            if (rc != 0) return cleanup_failed_prepare(state, rc, thread_attached);
        }
        runner->mark_native_run_prepared(state);
        return 0;
    } catch (...) {
        if (state != nullptr) return cleanup_failed_prepare(state, PTO_RUNTIME_ERR_INTERNAL, thread_attached);
        publish_released_preparation(runtime, descriptor->run_epoch);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_prepare_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
) {
    return prepare_native_run(ctx, runtime, callable_id, args, config, descriptor, false);
}

int simpler_prepare_caller_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
) {
    return prepare_native_run(ctx, runtime, callable_id, args, config, descriptor, true);
}

static int launch_prepared_run(OnboardNativeRunContext *state, const NativeRunJoin *join);

int simpler_launch_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_launch_run");
    if (state == nullptr || state->phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared)
        return PTO_RUNTIME_ERR_INTERNAL;
    if (state->caller_prepared) return PTO_RUNTIME_ERR_UNSUPPORTED;
    // TEMPORARY (host_build_graph dsv4 bring-up): stop after prepare so the host
    // side — orchestration, graph construction and image staging — can be
    // measured while the device execution of that graph still stalls. Sitting in
    // launch (not simpler_run) covers the split prepare/launch/wait entry points
    // the chip subprocess uses, which never call simpler_run. Outputs are never
    // produced, so any run under this variable is a timing harness, not a test.
    // Delete this together with the variable once the stall is diagnosed.
    if (std::getenv("SIMPLER_SKIP_DEVICE_RUN") != nullptr) {
        // The host phase records describe the bind path this variable exists to
        // measure, so they are written here as well as in the device-run
        // teardown. Skipping the device must not skip the artifact.
        state->runner->write_host_phase_records_artifact(state->config.output_prefix, state->descriptor.pipeline_slot);
        state->launch_not_started_proven = true;
        // This timing-only run produces no device outputs. End the copy-back
        // obligation without reading them; finalization still releases bindings
        // and abandons the owned preparation through the ordinary cleanup path.
        state->copyback_rc = 0;
        state->copyback_returned = true;
        note_workspace_fact(state, WorkspaceManager::RunFact::CopybackReturned);
        state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
        return 0;
    }
    return launch_prepared_run(state, nullptr);
}

int simpler_validate_execution_context(DeviceContextHandle ctx) {
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->validate_current_context();
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_validate_caller_stream(DeviceContextHandle ctx, void *caller_stream) {
    if (ctx == nullptr || caller_stream == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->validate_caller_stream(caller_stream);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_launch_run_on_stream(
    DeviceContextHandle ctx, RuntimeHandle runtime, void *caller_stream, RuntimeHandle predecessor
) {
    OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_launch_run_on_stream");
    if (state == nullptr || state->phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared ||
        state->prepared_execution == nullptr)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    const int rc = state->runner->validate_caller_stream(caller_stream);
    if (rc != 0) return rc;
    if (state->caller_prepared) return PTO_RUNTIME_ERR_UNSUPPORTED;
    state->prepared_execution->caller_stream = caller_stream;
    return predecessor == nullptr ? launch_prepared_run(state, nullptr) :
                                    simpler_launch_run_joined(ctx, runtime, predecessor);
}

int simpler_submit_run_on_stream(DeviceContextHandle ctx, RuntimeHandle runtime, void *caller_stream) {
    auto *state = begin_run_operation(ctx, runtime, "simpler_submit_run_on_stream");
    if (state == nullptr || state->phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared ||
        !state->caller_prepared || !state->prepared_execution || state->caller_owns_submission)
        return PTO_RUNTIME_ERR_INVALID_STATE;
    try {
        int rc = state->runner->validate_caller_stream(caller_stream);
        if (rc != 0) return rc;
        rc = state->runner->prepare_caller_submission(state, *state->prepared_execution);
        if (rc != 0) return rc;
        state->prepared_execution->caller_stream = caller_stream;
        rc = launch_prepared_run(state, nullptr);
        state->caller_owns_submission = !state->launch_not_started_proven;
        if (rc == 0) {
            state->runner->yield_caller_submission(state, state->identity());
            state->runner_reserved = state->runner_claimed = false;
        }
        return rc;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int supports_joined_native_launch_ctx(DeviceContextHandle ctx) {
    if (ctx == nullptr || joined_native_launch_supported_impl() == 0) return 0;
    return static_cast<DeviceRunnerBase *>(ctx)->ready_to_join_launch() ? 1 : 0;
}

/**
 * Bind one named handle to the execution state that actually owns its
 * configuration, refusing anything that is not this context's live run.
 *
 * `native_run_context` already proves the storage carries this context's magic
 * and names this runner. What it cannot prove is that the handle is the run the
 * caller means: storage is reused across runs on the same slot, so a stale
 * token can still look structurally valid. The identity comparison below closes
 * that — the descriptor is immutable for the life of the context, and the
 * prepared execution carries the identity it was created with, so a prepared
 * state left over from an earlier run on this slot cannot match.
 *
 * Identity does not pin the storage; the caller's lane ownership, slot lease
 * and held locks do. This is a validation, not a lifetime guarantee, exactly as
 * for the other handle-taking entry points.
 */
static const DeviceRunnerBase::PreparedExecution *owned_prepared_execution(
    DeviceContextHandle ctx, RuntimeHandle handle, NativeRunPhase required_phase, const char *operation
) {
    OnboardNativeRunContext *state = native_run_context(ctx, handle, operation);
    if (state == nullptr) return nullptr;
    // A running context's configuration owner is its active execution; its
    // `prepared_execution` was moved out when the launch took it, so reading
    // that would read a hollow object. A prepared one has no active execution
    // yet and owns its own.
    const DeviceRunnerBase::PreparedExecution *prepared =
        (required_phase == NativeRunPhase::Running) ?
            (state->active_execution == nullptr ? nullptr : state->active_execution->prepared.get()) :
            state->prepared_execution.get();

    simpler::dfx::NativeRunHandleFacts facts;
    facts.phase = state->phase.load(std::memory_order_acquire);
    facts.runner_claimed = state->runner_claimed;
    facts.runner_reserved = state->runner_reserved;
    facts.has_execution = prepared != nullptr;
    if (prepared != nullptr) {
        facts.runtime_matches = prepared->runtime == state->runtime.get();
        facts.identity_matches = prepared->identity == state->identity();
        facts.slot_matches = prepared->pipeline_slot == state->descriptor.pipeline_slot;
    }
    if (!simpler::dfx::prepared_handle_is_owned(facts, required_phase)) return nullptr;
    return prepared;
}

int supports_joined_diagnostic_launch_ctx(DeviceContextHandle ctx, RuntimeHandle successor, RuntimeHandle predecessor) {
    if (ctx == nullptr || successor == nullptr || predecessor == nullptr) return 0;
    if (successor == predecessor) return 0;
    if (joined_diagnostic_launch_supported_impl() == 0) return 0;
    static constexpr const char *kOperation = "supports_joined_diagnostic_launch";
    const DeviceRunnerBase::PreparedExecution *succ =
        owned_prepared_execution(ctx, successor, NativeRunPhase::Prepared, kOperation);
    if (succ == nullptr) return 0;
    const DeviceRunnerBase::PreparedExecution *pred =
        owned_prepared_execution(ctx, predecessor, NativeRunPhase::Running, kOperation);
    if (pred == nullptr) return 0;
    // Two runs in one pipeline slot are refused by the pair decision below,
    // which is the one place that term is stated.
    return static_cast<DeviceRunnerBase *>(ctx)->can_join_diagnostic_run(*succ, *pred) ? 1 : 0;
}

int simpler_launch_run_joined(DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle predecessor) {
    OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_launch_run_joined");
    if (state == nullptr || state->phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared)
        return PTO_RUNTIME_ERR_INTERNAL;
    if (state->caller_prepared) return PTO_RUNTIME_ERR_UNSUPPORTED;
    OnboardNativeRunContext *ahead = native_run_context(ctx, predecessor, "simpler_launch_run_joined");
    if (ahead == nullptr || ahead == state) return PTO_RUNTIME_ERR_INTERNAL;

    // Everything below this point is a refusal the caller is meant to absorb by
    // launching ordinarily instead, so it reports UNSUPPORTED and mutates
    // nothing: the run is still Prepared and still launchable once it reaches
    // the front. Only a malformed request is an error.
    if (joined_native_launch_supported_impl() == 0) return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (!state->runner->ready_to_join_launch()) {
        LOG_INFO(
            "simpler_launch_run_joined: the runner cannot order a run behind another right now (%s)", state->trace_attrs
        );
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    if (ahead->phase.load(std::memory_order_acquire) != NativeRunPhase::Running || !ahead->runner_claimed) {
        LOG_INFO(
            "simpler_launch_run_joined: the named predecessor is not executing, so there is nothing to order behind "
            "(%s)",
            ahead->trace_attrs
        );
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    const NativeRunJoin join{ahead, ahead->identity()};
    if (!state->runner->has_whole_operator_boundary(join.predecessor_identity)) {
        LOG_INFO(
            "simpler_launch_run_joined: the named predecessor published no whole-operator boundary (%s)",
            ahead->trace_attrs
        );
        return PTO_RUNTIME_ERR_UNSUPPORTED;
    }
    // Deliberately *not* gated on whether that boundary has already fired. A
    // fired boundary is a satisfied ordering dependency, not a reason to refuse:
    // the queued wait is simply consumed at once, and the successor is still
    // correctly ordered after the predecessor's whole operator. Refusing there
    // would add a restriction the ordering model does not need — and it would
    // not establish anything either, because the boundary can fire in the
    // window between such a query and the submission completing.
    return launch_prepared_run(state, &join);
}

/**
 * Publish one joined launch's ordering observation onto the host trace.
 *
 * A point-in-time host span, on the mechanism the run's other markers already
 * use, so the record needs no API, no mailbox field and no protocol of its own
 * — and it is emitted at the default-visible timing tier, unlike a LOG_INFO
 * that the default threshold would suppress. It rides the run's own invocation
 * identity because the enclosing STRACE_CONTEXT is still bound here.
 *
 * Emitted whatever the answer. A reader that only ever saw the favourable case
 * could not tell silence from a negative result, and `observed` is separate
 * from `unfired` so a query that could not answer counts for neither side.
 */
static void emit_joined_launch_span(const DeviceRunnerBase::JoinedLaunchRecord &record) {
    char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
    (void)std::snprintf(
        attrs, sizeof(attrs),
        "s_epoch=%llu s_slot=%u s_disp=%llu p_epoch=%llu p_slot=%u p_disp=%llu observed=%d unfired=%d rc=%d",
        static_cast<unsigned long long>(record.successor.run_epoch), record.successor.pipeline_slot,
        static_cast<unsigned long long>(record.successor.dispatch_id),
        static_cast<unsigned long long>(record.predecessor.run_epoch), record.predecessor.pipeline_slot,
        static_cast<unsigned long long>(record.predecessor.dispatch_id), record.observed ? 1 : 0,
        record.predecessor_unfired ? 1 : 0, record.query_rc
    );
    STRACE_HOST_SPAN_AT_A("chip.run.joined_launch", STRACE_NOW_NS(), 0, 1, attrs);
}

/**
 * Take the execution claim and cross the device launch boundary.
 *
 * `join` is null for an ordinary launch, and then the claim is exclusive. A
 * non-null join is what the claim admits a second holder against, and what the
 * platform reads to queue the ordering edge; it is attached to the prepared run
 * at launch rather than at prepare because a prepared successor whose
 * predecessor retires first launches ordinarily.
 */
static int launch_prepared_run(OnboardNativeRunContext *state, const NativeRunJoin *join) {
    state->launch_not_started_proven = true;
    const bool kernel_mode = state->runner->execution_mode_latch().is_kernel();
    if (kernel_mode && (state->prepared_execution == nullptr || state->prepared_execution->caller_stream == nullptr)) {
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }

    if (!state->runner->accepts_new_run() || !state->runner_reserved) return PTO_RUNTIME_ERR_INTERNAL;
    if (state->prepared_execution == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    state->prepared_execution->join = join != nullptr ? *join : NativeRunJoin{};
    if (!state->runner->try_acquire_native_run(state, state->identity(), &state->launch_permit, join)) {
        LOG_ERROR("launch_prepared_run: execution claim is occupied (%s)", state->trace_attrs);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    state->runner_claimed = true;
    // The active predecessor may poison the device after this successor was
    // prepared but before the execution claim becomes available, and the fault
    // channel may have matched a notice to this device in the same window.
    const bool kernel_ready = !kernel_mode || state->runner->kernel_execution_state().accepts_dispatch();
    if (!kernel_ready || !state->runner->accepts_new_run()) {
        state->runner->release_native_run(state);
        state->runner_claimed = false;
        return kernel_ready ? PTO_RUNTIME_ERR_INTERNAL : PTO_RUNTIME_ERR_INVALID_STATE;
    }

    // launch_execution emits point-in-time markers from the DeviceRunner
    // without carrying trace identity through that interface. Restore the
    // prepared invocation on this API thread for the duration of the launch.
    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);
    state->runner_trace_start_ns = STRACE_NOW_NS();
    int rc = PTO_RUNTIME_ERR_INTERNAL;
    // Captured where it is known: the transaction's own report of how far
    // it got is what distinguishes a refusal that submitted nothing from
    // one that may have reached the device, and `launch` does not outlive
    // the block below.
    LaunchProgress progress = LaunchProgress::NotStarted;
    try {
        rc = state->runner->enter_run_thread();
        // Independent caller submissions retain their own prepared backing;
        // their cache entry may already have been replaced by another node.
        if (rc == 0 && !state->caller_prepared)
            rc = state->runner->revalidate_reused_arena(state->descriptor.pipeline_slot);
        if (rc == 0) {
            state->launch_not_started_proven = false;
            DeviceRunnerBase::LaunchOutcome launch =
                state->runner->launch_execution(std::move(state->prepared_execution), std::move(state->launch_permit));
            state->launch_not_started_proven = launch.progress == LaunchProgress::NotStarted;
            rc = launch.rc;
            progress = launch.progress;
            // Where the fact becomes true, and from the transaction's own
            // report of how far it got rather than from a pointer that a later
            // unwind could clear: any progress past NotStarted means this run
            // owns device work. Recorded before the receipt check below, so a
            // failure there cannot lose it.
            if (launch.progress != LaunchProgress::NotStarted) {
                note_workspace_fact(state, WorkspaceManager::RunFact::Launched);
            }
            state->prepared_execution = std::move(launch.prepared);
            state->active_execution = std::move(launch.active);
            if (launch.progress == LaunchProgress::Complete && !state->publish_acceptance(launch.receipt)) {
                LOG_ERROR("launch_prepared_run: launch receipt identity mismatch (%s)", state->trace_attrs);
                rc = PTO_RUNTIME_ERR_INTERNAL;
            }
            // Only once this submission has succeeded, and only for a joined
            // one. Read here rather than before the launch because the question
            // is whether the *completed* enqueue preceded the predecessor's
            // completion; a read taken earlier leaves the window between it and
            // the submission returning, which is exactly the window in doubt.
            if (rc == 0 && join != nullptr && launch.progress == LaunchProgress::Complete) {
                emit_joined_launch_span(state->runner->note_joined_launch(*join, state->identity()));
            }
        }
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    // A capacity refusal is the one non-zero result that is not this run's
    // outcome. The transaction proved it submitted nothing — `NotStarted` with
    // the prepared execution handed back — so the carrier stays exactly as the
    // caller prepared it and the next launch of this same identity is a real
    // launch, not a rejected one. Latching `Complete` here instead, as every
    // other non-zero result does, is what would make the approved wait-and-
    // resume unreachable: the retry would be refused for the phase rather than
    // taken. `Partial` is deliberately excluded — a submission that may have
    // reached the device is not retryable whatever code it carried.
    const bool retryable_capacity_refusal = rc == SIMPLER_RUNTIME_ERR_DIAGNOSTIC_CAPACITY_FULL &&
                                            progress == LaunchProgress::NotStarted &&
                                            state->active_execution == nullptr && state->prepared_execution != nullptr;
    if (retryable_capacity_refusal) {
        // The claim is given back so the next attempt can take it; the permit
        // it was granted against is re-minted by that attempt's own
        // `try_acquire_native_run`. No completion code is latched and no
        // runner-wall span is emitted: this run neither completed nor ran, and
        // publishing either would put a finished run's evidence on the
        // timeline of one that has not started.
        state->runner->release_native_run(state);
        state->runner_claimed = false;
        state->phase.store(NativeRunPhase::Prepared, std::memory_order_release);
        return rc;
    }
    if (rc != 0) {
        state->runner->invalidate_arena_initialization();
        state->verdict = observed_run_verdict(*state);
        state->verdict.record_error(rc, VerdictOrigin::Diagnostics);
        if (state->active_execution != nullptr) {
            state->phase.store(NativeRunPhase::Running, std::memory_order_release);
        } else {
            state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
            emit_native_run_runner_wall(state);
        }
        return rc;
    }
    state->phase.store(NativeRunPhase::Running, std::memory_order_release);
    return 0;
}

static void collect_completion_feedback(OnboardNativeRunContext *state) {
    if (state->completion_feedback_attempted || state->runtime == nullptr ||
        runtime_has_completion_feedback_impl == nullptr || runtime_collect_completion_feedback_impl == nullptr ||
        !runtime_has_completion_feedback_impl(state->runtime.get()))
        return;
    state->completion_feedback_attempted = true;
    const auto slot = state->descriptor.pipeline_slot;
    const auto epoch = state->descriptor.run_epoch;
    if (state->runner->read_device_run_result(slot, epoch) != 0 ||
        state->runner->device_run_terminal(slot, epoch).state != DeviceRunTerminalState::Succeeded)
        return;
    runtime_collect_completion_feedback_impl(state->runtime.get(), &state->host_api);
}

// The stopped chip cannot post again. Its exclusive queue claims last through physical retirement.
static UrmaWait urma_wait_budget(const OnboardNativeRunContext *state) {
    return state->host_api.urma.domains.empty() ? UrmaWait::poll() :
                                                  UrmaWait::for_ms(state->runner->stream_sync_timeout_ms());
}

static void log_stopped_urma_scan(const OnboardNativeRunContext *state, const char *stage, const char *outcome) {
    const auto &urma = state->host_api.urma;
    const auto snap = urma.last_pending_snapshot();
    const int scan_err = urma.last_scan_error();
    if (snap && snap->valid && snap->row != UINT32_MAX) {
        LOG_ERROR(
            "%s: URMA queue drain %s (%s) scan_err=%d domain=%u row=%u sq_head=%u sq_tail=%u "
            "submitted_cqe=%u cq_tail=%u sq_depth=%u cq_depth=%u owner=0x%llx reason=%s",
            stage, outcome, state->trace_attrs, scan_err, snap->domain_index, snap->row, snap->sq_head, snap->sq_tail,
            snap->submitted_cqe, snap->cq_tail, snap->sq_depth, snap->cq_depth,
            static_cast<unsigned long long>(snap->owner), snap->reason
        );
    } else {
        LOG_ERROR(
            "%s: URMA queue drain %s (%s) scan_err=%d (no row snapshot) domains=%zu reason=%s", stage, outcome,
            state->trace_attrs, scan_err, urma.domains.size(), snap && snap->valid ? snap->reason : "unknown"
        );
    }
}

static int stopped_urma_queue_status(OnboardNativeRunContext *state, UrmaWait mode, bool reclaim_failed_run = false) {
    auto &urma = state->host_api.urma;
    if (!urma.needs_drain()) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    // On first error delivery, offer one nonblocking scan. Explicit cleanup
    // retries may consume the caller's deadline, including collecting a prior
    // PENDING scan before starting a fresh one.
    const bool deliver_error = state->verdict.observable_code() != 0 && !reclaim_failed_run;
    urma.stopped_result = deliver_error ? observed_urma_queue_state(urma.check_stopped_queues_once(UrmaWait::poll())) :
                                          urma.check_stopped_queues(mode);
    if (urma.stopped_result == UrmaScanState::READY) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    if (urma.stopped_result == UrmaScanState::FAILED) {
        state->verdict.record_error(SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED, VerdictOrigin::OffchipEngine);
        if (!urma.stopped_failure_seen) {
            urma.stopped_failure_seen = true;
            state->runner->invalidate_arena_initialization();
            log_stopped_urma_scan(state, "stopped_urma_queue_status", "failed");
        }
        return SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED;
    }
    return state->verdict.origin == VerdictOrigin::OffchipEngine ? state->verdict.code :
                                                                   static_cast<int>(SIMPLER_NATIVE_RUN_POLL_NOT_READY);
}

static void log_pending_urma_timeout_once(OnboardNativeRunContext *state, const char *stage) {
    if (state == nullptr || state->urma_timeout_logged) return;
    state->urma_timeout_logged = true;
    log_stopped_urma_scan(state, stage, "timed out");
}

static void record_drain_verdict(OnboardNativeRunContext *state, const DrainOutcome &drain) {
    state->verdict = observed_run_verdict(*state);
    // A drain may fail during Host cleanup or peer cancellation before observing a stream.
    state->verdict.record_error(drain.device_rc, VerdictOrigin::Diagnostics);
    state->verdict.record_error(drain.diagnostics_rc, VerdictOrigin::Diagnostics);
    if (drain.physical_complete && state->active_execution && state->active_execution->prepared)
        state->active_execution->prepared->physical_complete = true;
}

static int retire_completed_native_run(
    OnboardNativeRunContext *state, UrmaWait mode, bool *urma_pending = nullptr, bool after_blocking_wait = false
) {
    if (urma_pending != nullptr) *urma_pending = false;
    if (state->execution_retired) return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
    if (state->active_execution == nullptr) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    if (!state->host_api.urma.domains.empty()) {
        const auto &prepared = state->active_execution->prepared;
        if (!prepared) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        // Blocking and cooperative waits can prove the chip has stopped before
        // stream retirement. Poll only when there is no retained proof.
        if (!prepared->physical_complete) {
            if (!prepared->resources_owned) return SIMPLER_NATIVE_RUN_POLL_ERROR;
            const int rc = state->runner->poll_execution(*state->active_execution);
            if (rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return rc;
            prepared->physical_complete = true;
        }
        const int queues = stopped_urma_queue_status(state, mode);
        if (queues == SIMPLER_NATIVE_RUN_POLL_NOT_READY) {
            if (urma_pending != nullptr) *urma_pending = true;
            if (mode.blocking()) return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
        }
        if (queues != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return queues;
    }
    const int rc = after_blocking_wait ? state->runner->retire_execution_after_wait(*state->active_execution) :
                                         state->runner->retire_completed_execution(*state->active_execution);
    state->verdict = observed_run_verdict(*state);
    if (rc != SIMPLER_NATIVE_RUN_POLL_COMPLETE) return rc;
    note_workspace_fact(state, WorkspaceManager::RunFact::DrainProvedComplete);
    if (!state->verdict.has_error()) collect_completion_feedback(state);
    const bool pending_outputs =
        state->runtime != nullptr && std::any_of(
                                         state->runtime->tensor_leases().begin(), state->runtime->tensor_leases().end(),
                                         [](const TensorLease &lease) {
                                             return lease.dev_ptr != nullptr && lease.host_ptr != nullptr &&
                                                    lease.size != 0 && lease.needs_copy_back;
                                         }
                                     );
    if (!state->runner->retire_run_workspace(
            state->descriptor.pipeline_slot, state->descriptor.run_epoch, pending_outputs, &state->retired_host_staging
        ))
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    // No host-output reader remains for a device-only/input-only call. Its
    // bindings and large host Runtime can end independently of error observation.
    if (!pending_outputs && state->runtime != nullptr) {
        const int release_rc = release_run_bindings_impl(state->runtime.get(), &state->host_api);
        if (release_rc != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        state->copyback_returned = true;
        state->bindings_released = true;
        note_workspace_fact(state, WorkspaceManager::RunFact::CopybackReturned);
        note_workspace_fact(state, WorkspaceManager::RunFact::BindingsReleased);
        state->active_execution->prepared->runtime = nullptr;
        state->runtime.reset();
    }
    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);
    emit_native_run_runner_wall(state);
    emit_device_phase_markers(state->runner, state->descriptor.pipeline_slot);
    emit_device_boundary_marks(state);
    state->runner->release_device_run_timing(state->descriptor.pipeline_slot);
    state->clock_alignment_log_required =
        state->runner->host_clock_alignment_log_required(state->descriptor.pipeline_slot);
    // Transfer any caller facts owned by this reservation before yielding the slot.
    if (!state->runner->retire_caller_buffer_carrier(state, state->identity())) return SIMPLER_NATIVE_RUN_POLL_ERROR;
    if (state->runner_claimed) {
        STRACE("chip.run.claim_release");
        state->runner->release_native_run(state);
        state->runner_claimed = false;
    }
    if (state->runner_reserved) {
        state->runner->release_native_run_reservation(state);
        state->runner_reserved = false;
    }
    state->host_api.urma.retire_queues();
    state->last_use_proved = true;
    state->execution_retired = true;
    state->verdict.record_error(
        state->active_execution->prepared->retirement_diagnostics_rc, VerdictOrigin::Diagnostics
    );
    state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
    return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
}

int simpler_query_run_completion(DeviceContextHandle ctx, RuntimeHandle runtime) {
    try {
        OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_query_run_completion");
        if (state == nullptr || state->caller_owns_submission) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        const NativeRunPhase phase = state->phase.load(std::memory_order_acquire);
        if (state->last_use_proved || (state->active_execution == nullptr && state->launch_not_started_proven))
            return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        if (phase == NativeRunPhase::Prepared || state->active_execution == nullptr)
            return SIMPLER_NATIVE_RUN_POLL_ERROR;
        const auto &prepared = state->active_execution->prepared;
        // A failed drain also retires the progress slot. Once its boundaries
        // are gone, only the carrier's recorded physical evidence is usable.
        if (!prepared) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        if (!prepared->resources_owned)
            return prepared->physical_complete ? SIMPLER_NATIVE_RUN_POLL_COMPLETE : SIMPLER_NATIVE_RUN_POLL_ERROR;
        if (enter_run_thread(*state) != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        // A borrowed stream has a separate caller-tail fence even after the chip stops.
        if (prepared->physical_complete && prepared->caller_stream == nullptr && !state->host_api.urma.domains.empty())
            return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        return state->runner->poll_execution(*state->active_execution);
    } catch (...) {
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
}

extern "C" __attribute__((weak)) int peer_cancel_supported_impl(void) { return 0; }

int simpler_bind_peer_cancel(DeviceContextHandle ctx, RuntimeHandle runtime, const int32_t *request) {
    try {
        if (!peer_cancel_supported_impl()) return PTO_RUNTIME_ERR_UNSUPPORTED;
        OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_bind_peer_cancel");
        if (state == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
        if (request == nullptr) {
            state->detach_peer_cancel();
            return 0;
        }
        return state->bind_peer_cancel(request) ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_poll_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    try {
        auto *state = begin_run_operation(ctx, runtime, "simpler_poll_run");
        if (state == nullptr || state->caller_owns_submission) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        const auto phase = state->phase.load(std::memory_order_acquire);
        if (phase == NativeRunPhase::Prepared) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        if (state->execution_retired || (phase == NativeRunPhase::Complete && state->launch_not_started_proven))
            return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
        if (enter_run_thread(*state) != 0 || state->poll_peer_cancel() != 0) return SIMPLER_NATIVE_RUN_POLL_ERROR;
        const int rc = retire_completed_native_run(state, UrmaWait::poll());
        return rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED ? SIMPLER_NATIVE_RUN_POLL_ERROR : rc;
    } catch (...) {
        return SIMPLER_NATIVE_RUN_POLL_ERROR;
    }
}

int simpler_inspect_run_state(DeviceContextHandle ctx, RuntimeHandle runtime, SimplerNativeRunState *out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const auto *state = native_run_context(ctx, runtime, "simpler_inspect_run_state");
    if (state == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    *out = state->snapshot(observed_run_verdict(*state));
    return 0;
}

static int query_stopped_stream_error(OnboardNativeRunContext *state) {
    if (!state->verdict.stream_settled && state->active_execution != nullptr) {
        const int rc = state->runner->query_execution_error_nonblocking(*state->active_execution);
        state->verdict = observed_run_verdict(*state);
        if (rc != 0) return state->verdict.observable_code(rc);
    }
    return state->verdict.observable_code();
}

static int advance_native_run_observation(
    DeviceContextHandle ctx, RuntimeHandle runtime, int *complete, bool cooperative, const char *api
) {
    if (complete == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    *complete = 0;
    try {
        auto *state = begin_run_operation(ctx, runtime, api);
        if (state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        if (state->caller_owns_submission) return PTO_RUNTIME_ERR_UNSUPPORTED;
        if (state->execution_retired) {
            *complete = 1;
            return 0;
        }
        const int attach_rc = enter_run_thread(*state);
        if (attach_rc != 0) return attach_rc;
        if (state->active_execution == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
        const std::optional<int> cancel_rc = cooperative ? state->progress_peer_cancel_observation() :
                                                           std::optional<int>(state->await_peer_cancel_progress());
        if (!cancel_rc || *cancel_rc != 0) return observed_run_verdict(*state).observable_code(cancel_rc.value_or(0));
        const std::optional<int> progress =
            cooperative ? state->runner->progress_execution_proofs(*state->active_execution) :
                          std::optional<int>(state->runner->wait_execution_proofs(*state->active_execution));
        state->verdict = observed_run_verdict(*state);
        if (!progress) return state->verdict.observable_code();
        if (*progress != 0) return state->verdict.observable_code(*progress);
        bool urma_pending = false;
        const auto budget = cooperative ? UrmaWait::poll() : urma_wait_budget(state);
        const auto terminal_observation = [&](int rc) -> std::optional<int> {
            state->verdict = observed_run_verdict(*state);
            if (rc == SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
                state->urma_observation_deadline.reset();
                *complete = 1;
                return 0;
            }
            if (state->verdict.observable_code() != 0) {
                state->urma_observation_deadline.reset();
                return rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED ? query_stopped_stream_error(state) :
                                                                    state->verdict.code;
            }
            return std::nullopt;
        };
        const auto pending_stream_error = [&] {
            return !state->verdict.stream_settled && state->active_execution != nullptr ?
                       query_stopped_stream_error(state) :
                       0;
        };
        const int retire_rc = retire_completed_native_run(state, budget, &urma_pending, !cooperative);
        if (const auto terminal = terminal_observation(retire_rc)) return *terminal;
        if (retire_rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING) {
            state->urma_observation_deadline.reset();
            if (const int verdict_rc = pending_stream_error(); verdict_rc != 0) return verdict_rc;
            log_pending_urma_timeout_once(state, api);
            return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
        }
        // Cooperative progress leaves an unready non-URMA step (including a
        // busy stream-pair retirement) to the next call, while bounding stalled
        // post-chip-stop URMA drain to stream_sync_timeout_ms().
        if (retire_rc == SIMPLER_NATIVE_RUN_POLL_NOT_READY) {
            if (!cooperative) {
                state->urma_observation_deadline.reset();
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            if (!urma_pending || (state->verdict.stream_settled && !state->verdict.has_error())) {
                state->urma_observation_deadline.reset();
                return 0;
            }
            const auto now = UrmaWait::Clock::now();
            if (!state->urma_observation_deadline.has_value()) {
                state->urma_observation_deadline =
                    now + std::chrono::milliseconds(state->runner->stream_sync_timeout_ms());
            }
            if (now < *state->urma_observation_deadline) return 0;
            bool final_urma_pending = false;
            const int final_rc = retire_completed_native_run(state, UrmaWait::for_ms(1), &final_urma_pending);
            if (const auto terminal = terminal_observation(final_rc)) return *terminal;
            if (final_rc == SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING ||
                (final_rc == SIMPLER_NATIVE_RUN_POLL_NOT_READY && final_urma_pending)) {
                log_pending_urma_timeout_once(state, api);
                if (const int verdict_rc = pending_stream_error(); verdict_rc != 0) {
                    state->urma_observation_deadline.reset();
                    return verdict_rc;
                }
                state->urma_observation_deadline =
                    now + std::chrono::milliseconds(state->runner->stream_sync_timeout_ms());
                return SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
            }
            state->urma_observation_deadline.reset();
            if (final_rc == SIMPLER_NATIVE_RUN_POLL_NOT_READY) return 0;
            return final_rc;
        }
        state->urma_observation_deadline.reset();
        return retire_rc;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_progress_run_observation(DeviceContextHandle ctx, RuntimeHandle runtime, int *complete) {
    return advance_native_run_observation(ctx, runtime, complete, true, "simpler_progress_run_observation");
}

// A queue or cleanup result does not settle the stream. Only an actual observation or a proved
// unsubmitted operation can supply a successful verdict.
static int observe_stopped_run_stream(OnboardNativeRunContext *state, DeviceRunnerBase::StreamDeadline deadline) {
    if (!state->chip_stopped()) {
        // A failed drain may already have retired the only usable fence. Its
        // diagnostics are terminal even though no stream verdict was observed.
        if (state->execution_drain_finished && state->verdict.has_error()) return state->verdict.code;
        return state->verdict.observable_code(SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
    }
    if (!state->verdict.stream_settled && state->active_execution && state->active_execution->prepared) {
        bool probed = false;
        const int rc = state->runner->observe_stopped_execution_verdict(*state->active_execution, deadline, &probed);
        state->verdict = observed_run_verdict(*state);
        if (rc != 0) return state->verdict.observable_code(rc);
        if (probed) state->verdict.record_stream_clean();
    }
    return state->verdict.observable_code(state->verdict.stream_settled ? 0 : SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE);
}

int simpler_collect_run_verdict(DeviceContextHandle ctx, RuntimeHandle runtime, int timeout_ms) {
    try {
        using Clock = std::chrono::steady_clock;
        std::optional<Clock::time_point> deadline;
        if (timeout_ms > 0) deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        else if (timeout_ms == 0) deadline = Clock::time_point::min();
        auto *state = begin_run_operation(ctx, runtime, "simpler_collect_run_verdict");
        if (state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        if (state->caller_owns_submission) return PTO_RUNTIME_ERR_UNSUPPORTED;
        if (state->phase.load(std::memory_order_acquire) == NativeRunPhase::Prepared)
            return PTO_RUNTIME_ERR_INVALID_STATE;
        const int attach_rc = enter_run_thread(*state);
        if (attach_rc != 0) return attach_rc;
        if (!state->active_execution && state->launch_not_started_proven) return state->verdict.code;
        const int rc = observe_stopped_run_stream(state, deadline);
        if (rc != 0 || state->last_use_proved) return rc;
        return state->host_api.urma.domains.empty() ? SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE :
                                                      SIMPLER_NATIVE_RUN_URMA_DRAIN_PENDING;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_wait_run_completion(DeviceContextHandle ctx, RuntimeHandle runtime) {
    int complete = 0;
    return advance_native_run_observation(ctx, runtime, &complete, false, "simpler_wait_run_completion");
}

// The chip's stream result is already recorded. Keep an unready engine retryable.
static int finish_stopped_urma_wait(
    OnboardNativeRunContext *state, std::optional<UrmaWait> &budget, bool reclaim_failed_run = false
) {
    // The queue owns its budget from chip stop through the last check in this invocation.
    if (!budget) budget = urma_wait_budget(state);
    const int queues = stopped_urma_queue_status(state, *budget, reclaim_failed_run);
    if (queues != SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
        if (queues == SIMPLER_NATIVE_RUN_POLL_NOT_READY) {
            log_pending_urma_timeout_once(state, "finish_stopped_urma_wait");
        }
        return state->verdict.code != 0 ? state->verdict.code : SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    }
    state->host_api.urma.retire_queues();
    state->last_use_proved = true;
    emit_native_run_runner_wall(state);
    note_workspace_fact(state, WorkspaceManager::RunFact::DrainProvedComplete);
    state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
    return state->verdict.code;
}

static int wait_native_run(OnboardNativeRunContext *state, std::optional<UrmaWait> &budget) {
    if (state->caller_owns_submission) return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (state->phase.load(std::memory_order_acquire) == NativeRunPhase::Prepared) return PTO_RUNTIME_ERR_INTERNAL;
    if (!state->active_execution && state->launch_not_started_proven) return state->verdict.code;
    const bool needs_drain = state->needs_execution_drain();
    if (!needs_drain && state->verdict.stream_settled && state->last_use_proved) return state->verdict.code;
    // Context refusal precedes observation and remains retryable.
    const int attach_rc = enter_run_thread(*state);
    if (attach_rc != 0) return attach_rc;
    if (!needs_drain) {
        const int rc = observe_stopped_run_stream(state, std::nullopt);
        if (state->last_use_proved) return rc;
        if (state->chip_stopped() && !state->host_api.urma.domains.empty() &&
            (state->verdict.stream_settled || state->verdict.observable_code() != 0)) {
            return finish_stopped_urma_wait(state, budget);
        }
        return rc != 0 ? rc : SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    }
    DrainOutcome drain{};
    note_workspace_fact(state, WorkspaceManager::RunFact::DrainAttempted);
    try {
        if (state->active_execution != nullptr) {
            drain = state->drain_with_peer_cancel();
        } else if (state->launch_not_started_proven) {
            drain = DrainOutcome::device_complete(0);
        } else {
            quarantine_undrained_run(*state->runner, drain.device_rc);
        }
    } catch (...) {
        quarantine_undrained_run(*state->runner, drain.device_rc);
        LOG_ERROR("simpler_wait_run: drain threw (%s)", state->trace_attrs);
        return drain.device_rc;
    }
    // A bounded progress wait has not observed a stream verdict. Keep the
    // carrier retryable so a later wait/finalize can still deliver cancellation.
    if (drain.device_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE && !drain.physical_complete)
        return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    if (!drain.physical_complete) quarantine_undrained_run(*state->runner, drain.device_rc);
    record_drain_verdict(state, drain);
    if (state->verdict.has_error()) state->runner->invalidate_arena_initialization();
    if (drain.physical_complete && !state->host_api.urma.domains.empty()) {
        return finish_stopped_urma_wait(state, budget);
    }
    state->last_use_proved = state->last_use_proved || drain.physical_complete;
    if (state->last_use_proved) {
        note_workspace_fact(state, WorkspaceManager::RunFact::DrainProvedComplete);
        state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
    }
    emit_native_run_runner_wall(state);
    return state->verdict.code;
}

int simpler_wait_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    auto *state = begin_run_operation(ctx, runtime, "simpler_wait_run");
    std::optional<UrmaWait> budget;
    return state ? wait_native_run(state, budget) : PTO_RUNTIME_ERR_INTERNAL;
}

/**
 * #2267's late-read retention fixture. See run_retention_probe.h for what it
 * replaces and why production cannot produce the state it measures.
 *
 * This entry only resolves and validates the two runs; the sequence itself
 * lives beside the peer. On return the predecessor is still Running and the
 * successor is Complete, so the caller finalizes each exactly as it would after
 * an ordinary wait — the predecessor's drain, its DFX teardown and its
 * copy-back are all the production path, reached from the phase it is left in.
 */
int simpler_probe_run_retention(
    DeviceContextHandle ctx, RuntimeHandle runtime, RuntimeHandle runtime_successor,
    const RunRetentionProbeConfig *config, RunRetentionProbeReport *report
) {
    if (config == nullptr || report == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_probe_run_retention");
    if (state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    if (state->phase.load(std::memory_order_acquire) != NativeRunPhase::Running || state->active_execution == nullptr) {
        LOG_ERROR("simpler_probe_run_retention: the predecessor must be launched and still own device work");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    OnboardNativeRunContext *successor = nullptr;
    if (config->launch_successor != 0) {
        successor = native_run_context(ctx, runtime_successor, "simpler_probe_run_retention");
        if (successor == nullptr || successor == state) {
            LOG_ERROR("simpler_probe_run_retention: the successor must be a second prepared run");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        if (successor->phase.load(std::memory_order_acquire) != NativeRunPhase::Prepared ||
            successor->prepared_execution == nullptr) {
            LOG_ERROR("simpler_probe_run_retention: the successor must be prepared and not launched");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    if (state->host_api.urma.needs_drain() || (successor && successor->host_api.urma.needs_drain()))
        return PTO_RUNTIME_ERR_UNSUPPORTED;

    int rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        rc = enter_run_thread(*state);
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        LOG_ERROR("simpler_probe_run_retention: attach_current_thread failed: %d", rc);
        return rc;
    }

    std::unique_ptr<DeviceRunnerBase::ActiveExecution> active_successor;
    // The fixture performs the successor's drain itself, so the facts that
    // drain establishes are its to report. Starts as "no device evidence",
    // which is what a successor it never launched leaves it at.
    DrainOutcome successor_drain{};
    std::unique_ptr<DeviceRunnerBase::PreparedExecution> no_successor;
    // Passed as an lvalue so a successor the fixture never consumes — a refused
    // arm, or a launch that did not reach the device — comes back still owned by
    // its own context, which is what will release it.
    std::unique_ptr<DeviceRunnerBase::PreparedExecution> &successor_prepared =
        successor != nullptr ? successor->prepared_execution : no_successor;
    try {
        rc = run_retention_probe(
            *state->runner, *state->active_execution, successor_prepared, *config, report, &active_successor,
            &successor_drain
        );
    } catch (...) {
        LOG_ERROR("simpler_probe_run_retention: the sequence threw");
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }

    if (successor != nullptr) {
        successor->active_execution = std::move(active_successor);
        if (successor->active_execution != nullptr) {
            // The fixture launched it, so the successor owns device work from
            // here. Reported for the successor's own identity, not this run's.
            note_workspace_fact(successor, WorkspaceManager::RunFact::Launched);
            // And the fixture drained it, which is the only place that drain is
            // performed: `simpler_finalize_run` skips its own drain for a run
            // already Complete, so a fact this call does not report is a fact
            // that run never gets. Without it the successor cannot retire, and
            // `ContextDestroyed` quarantines every block it referenced —
            // leaving the next run on its slot unable to register as a consumer
            // of a region the arena still publishes.
            note_workspace_fact(successor, WorkspaceManager::RunFact::DrainAttempted);
            // The device half alone, exactly as the ordinary wait decides it: a
            // diagnostics ownership failure still fails the run, and is not
            // evidence that the device finished.
            const bool stopped =
                successor_drain.physical_complete &&
                stopped_urma_queue_status(successor, urma_wait_budget(successor)) == SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            if (successor_drain.device_rc == 0 && stopped) {
                note_workspace_fact(successor, WorkspaceManager::RunFact::DrainProvedComplete);
            }
            successor->execution_drain_finished = true;
            record_drain_verdict(successor, successor_drain);
            successor->last_use_proved = stopped;
            if (stopped) successor->host_api.urma.retire_queues();
            if (successor->verdict.has_error()) successor->runner->invalidate_arena_initialization();
            successor->phase.store(NativeRunPhase::Complete, std::memory_order_release);
            emit_native_run_runner_wall(successor);
        }
        // Otherwise it never reached the device and is still Prepared, which is
        // the state finalize already knows how to abort.
    }
    return rc;
}

enum class NativeFinalizeMode { StrongObserve, FrameworkTransfer };

static int finalize_native_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, bool deliver_outputs,
    NativeFinalizeMode mode = NativeFinalizeMode::StrongObserve, std::optional<UrmaWait> queue_budget = std::nullopt,
    DeviceRunnerBase::StreamDeadline deadline = std::nullopt
) try {
    OnboardNativeRunContext *state = begin_run_operation(ctx, runtime, "simpler_finalize_run");
    if (state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    const auto budget_expired = [&] {
        return deadline && UrmaWait::Clock::now() >= *deadline;
    };
    if (budget_expired()) return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    // A refusal while releasing a preparation is this operation's error. Confirmed execution
    // and off-chip errors remain deliverable while a submitted run still owns its storage.
    const auto cleanup_error = [&](int rc) {
        return state->active_execution && state->verdict.origin >= VerdictOrigin::OffchipEngine ? state->verdict.code :
                                                                                                  rc;
    };
    // A refused environment leaves the run owned for a retry on its context.
    const int context_rc = state->runner->validate_current_context();
    state->context_refusal_code = context_rc;
    if (context_rc != 0) return context_rc;
    const bool transfer = mode == NativeFinalizeMode::FrameworkTransfer;
    if (transfer) {
        if (!state->framework_transfer_eligible || state->caller_owns_submission || !state->needs_execution_drain() ||
            !state->execution_retired || !state->last_use_proved || !state->copyback_returned ||
            !state->bindings_released || state->active_execution == nullptr ||
            state->active_execution->prepared == nullptr)
            return PTO_RUNTIME_ERR_INVALID_STATE;
        if (state->verdict.has_error()) return state->verdict.code;
        // Allocate the owed pair before the first destructive cleanup step.
        state->runner->retain_framework_observation(state->active_execution->prepared->streams);
    }
    NativeRunPhase phase = state->phase.load(std::memory_order_acquire);
    const uint64_t trace_inv = state->trace_inv;
    const uint64_t trace_hid = state->trace_hid;
    const long long trace_start_ns = state->trace_start_ns;
    const uint64_t clock_log_offset = state->clock_log_offset;
    const uint64_t run_epoch = state->descriptor.run_epoch;
    const bool no_submission = state->launch_not_started_proven;
    const std::string output_prefix = state->config.output_prefix;
    char trace_attrs[sizeof(state->trace_attrs)];
    std::memcpy(trace_attrs, state->trace_attrs, sizeof(trace_attrs));

    STRACE_CONTEXT(state->trace_inv, state->trace_hid, 1);

    int execution_rc = state->verdict.code;
    const bool caller_owned = state->caller_owns_submission;
    // The launch owner covers both submitted and potentially submitted work:
    // a backend exception is Partial and keeps its ActiveExecution. Only an
    // explicit NotStarted result hands back PreparedExecution for rollback.
    // Caller-owned submissions reach this point after the caller ends all uses.
    const bool launched = !caller_owned && state->active_execution != nullptr;
    // A live eager ActiveExecution proves this run reached the device; the converse
    // is not, which is why the launch transaction reports its own progress
    // where it happens. The ledger keeps that earlier report, so the branch
    // below can only ever add "never submitted" to a run no launch claimed.
    // Drain and copy-back need the correct current device. Program owns that
    // binding; a borrowed context only verifies the caller's binding.
    int attach_rc = PTO_RUNTIME_ERR_INTERNAL;
    try {
        attach_rc = enter_run_thread(*state);
    } catch (...) {
        attach_rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (attach_rc != 0) {
        // Completion does not authorize cleanup on a thread whose binding was
        // refused. Keep this call's observation and IO owners unchanged for retry.
        if (phase == NativeRunPhase::Running && launched) quarantine_undrained_run(*state->runner, attach_rc);
        // No cleanup obligation has ended on a refused binding. Keep the carrier
        // for retry, including an unlaunched preparation, and prevent relaunch
        // once its owner has requested finalization.
        if (!launched) state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
        LOG_ERROR("simpler_finalize_run: attach_current_thread failed: %d (%s)", attach_rc, state->trace_attrs);
        return attach_rc;
    }
    if (budget_expired()) return SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
    auto *prepared =
        state->active_execution ? state->active_execution->prepared.get() : state->prepared_execution.get();
    const bool caller_submitted = caller_owned && state->active_execution != nullptr;
    const bool caller_reference = prepared != nullptr && prepared->caller_owns_submission;
    if (caller_submitted && !state->last_use_proved) {
        if (!state->execution_drain_finished) {
            const int rc = state->runner->finish_caller_submission(*state->active_execution, deadline);
            state->verdict = observed_run_verdict(*state);
            if (rc != 0) return rc;
            // Later work on the caller's stream does not belong to this submission.
            if (prepared != nullptr) prepared->physical_complete = true;
            state->execution_drain_finished = true;
        }
        execution_rc = finish_stopped_urma_wait(state, queue_budget, deadline.has_value());
        if (!state->last_use_proved) return execution_rc;
    }
    if (prepared && prepared->diagnostic_window_open) {
        const int rc = state->runner->close_caller_diagnostics(*prepared);
        if (rc != 0) return cleanup_error(rc);
    }
    note_workspace_fact(
        state, launched || caller_submitted ? WorkspaceManager::RunFact::Launched :
                                              WorkspaceManager::RunFact::NoDeviceSubmission
    );
    if (deadline && launched && (!state->last_use_proved || !state->verdict.stream_settled)) {
        // Do not re-enter a blocking drain to prove a live chip has stopped.
        // Once it has stopped, use the same remaining budget to observe the
        // original streams and to resume the off-chip queue scan.
        if (!state->last_use_proved && !state->chip_stopped()) {
            if (!state->execution_drain_finished) (void)retire_completed_native_run(state, UrmaWait::poll());
            if (!state->chip_stopped()) {
                return state->execution_drain_finished && state->verdict.has_error() ?
                           state->verdict.code :
                           SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
            }
        }
        execution_rc = observe_stopped_run_stream(state, deadline);
        if (!state->verdict.stream_settled || budget_expired()) {
            return execution_rc != 0 ? execution_rc : SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
        }
        if (!state->last_use_proved && state->chip_stopped() && !state->host_api.urma.domains.empty()) {
            const int queues = stopped_urma_queue_status(state, *queue_budget, /*reclaim_failed_run=*/true);
            if (queues != SIMPLER_NATIVE_RUN_POLL_COMPLETE) {
                return state->host_api.urma.stopped_result == UrmaScanState::FAILED ?
                           state->verdict.code :
                           SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE;
            }
        }
    }
    if (!transfer && launched) {
        execution_rc = wait_native_run(state, queue_budget);
        if (state->context_refusal_code != 0) return state->context_refusal_code;
        if (execution_rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) return execution_rc;
    }
    if ((launched || caller_submitted) && execution_rc != 0) state->runner->invalidate_arena_initialization();
    if (launched && !state->last_use_proved) {
        // A cached error is not permission to release a live or unknown reader.
        // Keep the carrier, IO, actual streams and all unresolved cleanup debt.
        return execution_rc != 0 ? execution_rc : PTO_RUNTIME_ERR_INTERNAL;
    }
    // Cleanup has begun, including for an unlaunched preparation. A failed
    // cleanup may be retried, but must never make the carrier launchable again.
    state->phase.store(NativeRunPhase::Complete, std::memory_order_release);
    emit_native_run_runner_wall(state);

    int validation_rc = transfer ? 0 : PTO_RUNTIME_ERR_INTERNAL;
    if (transfer && launched) (void)state->runner->consume_device_fault_notices();
    try {
        if (transfer) {
            // Physical retirement already ended DEVICE/NONE IO and bindings.
            // No result observation or successful verdict is manufactured here.
        } else if (attach_rc == 0) {
            if (launched && execution_rc == 0) collect_completion_feedback(state);
            // Error detail comes from the original call-owned record.
            if (launched && execution_rc != 0) {
                (void)state->runner->read_device_run_result(
                    state->descriptor.pipeline_slot, state->descriptor.run_epoch
                );
                report_terminal_disagreement(state, execution_rc);
            }
            if (launched) {
                // A separate axis from this run's outcome: a notification names a
                // device and a stream, carries no run identity, and can arrive
                // late — 16 s is the longest lag measured, not a bound the SDK
                // promises — so it can name a fault from an earlier run than this
                // one, and cannot say whether any run was impaired. `execution_rc`
                // is settled above and is not read or written here; a matched
                // notice refuses *future* admission and nothing else.
                const uint64_t own_stream_faults = state->runner->consume_device_fault_notices();
                if (own_stream_faults != 0) {
                    LOG_WARN(
                        "device fault channel matched %llu notice(s) to this runner's run streams while finalizing "
                        "%s; this run's own outcome is unchanged and the device refuses further admission",
                        static_cast<unsigned long long>(own_stream_faults), state->trace_attrs
                    );
                }
            }
            {
                STRACE("chip.run.validate");
                const DeviceRunTerminal terminal =
                    state->runner->device_run_terminal(state->descriptor.pipeline_slot, state->descriptor.run_epoch);
                if (execution_rc != 0) {
                    state->host_api.set_observed_run_status(
                        terminal.state == DeviceRunTerminalState::Failed ? terminal.code : 0
                    );
                }
                // Device-only calls may have retired their Runtime before the
                // explicit observer reports an error. Their cached run record
                // remains call-owned; report it without visiting tensor bindings.
                if (state->copyback_returned && launched && execution_rc != 0 && !state->failure_reported) {
                    (void)copy_back_run_outputs_impl(nullptr, &state->host_api, execution_rc, 1);
                    state->failure_reported = true;
                }
                if (!state->copyback_returned) {
                    state->copyback_rc = !caller_owned && (deliver_outputs || execution_rc != 0) &&
                                                 (state->runtime != nullptr || execution_rc != 0) ?
                                             copy_back_run_outputs_impl(
                                                 state->runtime.get(), &state->host_api,
                                                 launched ? execution_rc : PTO_RUNTIME_ERR_INTERNAL, launched ? 1 : 0
                                             ) :
                                             0;
                    state->copyback_returned = true;
                    state->failure_reported = launched && execution_rc != 0;
                    note_workspace_fact(state, WorkspaceManager::RunFact::CopybackReturned);
                }
                validation_rc = state->copyback_rc;
                // This run is the only user of its bindings, so they end here,
                // after output delivery or its refusal has ended that reader.
                // Returning at all is what ends the copy-back reader, whether
                // it read outputs or withheld them for a failed/rejected result;
                // the bindings are only proven released when their own code is
                // zero, because a failed release may leave a borrower behind.
                if (!state->bindings_released) {
                    const int release_rc = state->runtime != nullptr ?
                                               release_run_bindings_impl(state->runtime.get(), &state->host_api) :
                                               0;
                    if (release_rc != 0) return cleanup_error(validation_rc != 0 ? validation_rc : release_rc);
                    state->bindings_released = true;
                    note_workspace_fact(state, WorkspaceManager::RunFact::BindingsReleased);
                }
            }
            if (launched && execution_rc == 0 && !state->execution_retired) {
                emit_device_phase_markers(state->runner, state->descriptor.pipeline_slot);
                // Placed here and only here: this run's completion is established, which is what
                // each retrieval's own host-blocking completion step is called after.
                emit_device_boundary_marks(state);
            }
        } else {
            validation_rc = attach_rc;
        }
    } catch (...) {
        validation_rc = PTO_RUNTIME_ERR_INTERNAL;
    }

    if (state->copyback_returned && !state->bindings_released) return cleanup_error(validation_rc);
    // Unconditional: this run is over, so its slot's device-timing storage is
    // reusable whether or not the result was emitted above. A run that never
    // launched, failed, lost its attach, or threw has no result to read — but it
    // still owns the slot, so skipping this on those paths would leave the slot
    // armed forever and cost every later run on it its capture.
    if (!state->execution_retired && state->runner_reserved)
        state->runner->release_device_run_timing(state->descriptor.pipeline_slot);

    if (state->caller_owns_submission) {
        // The caller-stream drain retired this run's own event waits.
        if (state->prepared_execution) state->prepared_execution->resources_owned = false;
        if (state->active_execution && state->active_execution->prepared)
            state->active_execution->prepared->resources_owned = false;
    }
    int resources_rc = 0;
    if (state->prepared_execution != nullptr) {
        try {
            state->runner->abandon_prepared_execution(*state->prepared_execution);
        } catch (...) {
            resources_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
    }
    if (state->runner_resources_owned) {
        try {
            int abandon_rc = state->runner->abandon_native_run_resources(state->descriptor.pipeline_slot);
            if (resources_rc == 0) resources_rc = abandon_rc;
        } catch (...) {
            resources_rc = PTO_RUNTIME_ERR_INTERNAL;
        }
        if (resources_rc == 0) state->runner_resources_owned = false;
    }
    if (resources_rc != 0) return cleanup_error(validation_rc != 0 ? validation_rc : resources_rc);

    const bool export_clock_log =
        launched && execution_rc == 0 && validation_rc == 0 &&
        (state->execution_retired ? state->clock_alignment_log_required :
                                    state->runner->host_clock_alignment_log_required(state->descriptor.pipeline_slot));
    // Opportunistic, and only where attachment is proven: `attach_rc` is this
    // call's own result, and every device step above is guarded by it. This
    // keeps a steady-state workload from carrying an obsolete generation until
    // its next prepare, without ever guessing that the thread is attached.
    //
    // Recorded rather than returned here: this run's lease, slot and context
    // still have to be released below, and an error from a *previous* run's
    // block must not displace this run's own execution or validation failure.
    // It is folded into the return precedence last, so it is reported exactly
    // when nothing that outranks it went wrong.
    int reclaim_rc = 0;
    if (attach_rc == 0 && !caller_owned) {
        reclaim_rc = state->runner->reclaim_workspace_obsolete();
    }

    // The epoch selects this call's retained workspace facts when execution
    // retirement has already released the slot to a successor. Destruction
    // ends this call's IO ownership without changing that successor's record.
    if (state->runner_reserved && !state->execution_retired &&
        !state->runner->retire_caller_buffer_carrier(state, state->identity()))
        return cleanup_error(PTO_RUNTIME_ERR_INVALID_STATE);
    note_workspace_fact(state, WorkspaceManager::RunFact::ContextDestroyed);
    if (state->runner_claimed) {
        // The point a successor's launch becomes admissible. Ordering a
        // successor's device work against this boundary is what separates a
        // pipelined launch from a reordered one, and no other span marks it.
        STRACE("chip.run.claim_release");
        state->runner->release_native_run(state);
        state->runner_claimed = false;
    }
    if (state->runner_reserved) {
        state->runner->release_native_run_reservation(state);
        state->runner_reserved = false;
    }
    const int result_release_rc = state->runner->release_device_run_result(
        state->descriptor.pipeline_slot, state->descriptor.run_epoch, !launched || state->last_use_proved
    );
    if (caller_owned || state->caller_prepared) {
        if (result_release_rc != 0) return cleanup_error(result_release_rc);
        if (prepared) {
            const int backing_rc = state->runner->reclaim_caller_backing(*prepared);
            if (backing_rc != 0) return cleanup_error(backing_rc);
        }
        if (caller_owned || caller_reference) state->runner->release_caller_submission(state);
    }
    if (state->retired_host_staging != nullptr && state->runner->accepts_new_run()) {
        state->runner->free_tensor(state->retired_host_staging);
        state->retired_host_staging = nullptr;
    }
    const bool submitted = launched || caller_submitted;
    const bool last_use_proved = submitted && state->last_use_proved && state->bindings_released;
    if (submitted) {
        state->verdict.record_error(validation_rc, VerdictOrigin::Diagnostics);
        state->verdict.record_error(reclaim_rc, VerdictOrigin::Diagnostics);
        state->verdict.record_error(result_release_rc, VerdictOrigin::Diagnostics);
    }
    auto terminal = state->snapshot(observed_run_verdict(*state));
    int final_rc = submitted          ? terminal.verdict_code :
                   validation_rc != 0 ? validation_rc :
                   reclaim_rc != 0    ? reclaim_rc :
                                        result_release_rc;
    const bool preparation_released = !submitted && no_submission && final_rc == 0;
    if (preparation_released && state->caller_prepared) final_rc = terminal.verdict_code;
    state->runner->release_native_run_observation(state);
    if (!launched && !caller_owned && state->launch_not_started_proven) state->host_api.urma.retire_queues();
    destroy_native_run_context(state);
    emit_native_run_host_wall(trace_inv, trace_hid, trace_start_ns, trace_attrs);
    if (export_clock_log && final_rc == 0) {
        bool exported = false;
        try {
            exported = export_host_clock_alignment_log(output_prefix, trace_inv, clock_log_offset);
        } catch (...) {}
        if (!exported) {
            final_rc = PTO_RUNTIME_ERR_INTERNAL;
            terminal.verdict_code = final_rc;
            terminal.verdict_origin = SIMPLER_RUN_VERDICT_DIAGNOSTICS;
        }
    }
    if (last_use_proved) publish_proved_last_use(state, run_epoch, &terminal);
    if (preparation_released) publish_released_preparation(state, run_epoch);
    return final_rc;
} catch (...) {
    return PTO_RUNTIME_ERR_INTERNAL;
}

int simpler_transfer_completed_kernel_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    const int rc = finalize_native_run(ctx, runtime, false, NativeFinalizeMode::FrameworkTransfer);
    if (rc != 0 && ctx != nullptr) {
        auto *runner = static_cast<DeviceRunnerBase *>(ctx);
        if (runner->execution_mode_latch().is_kernel()) runner->kernel_execution_state().poison(rc);
    }
    return rc;
}

int simpler_observe_framework_submissions(DeviceContextHandle ctx, int *all_observed) {
    if (all_observed == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    *all_observed = 0;
    if (ctx == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->observe_framework_submissions(all_observed);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_finalize_run_with_delivery(DeviceContextHandle ctx, RuntimeHandle runtime, int deliver_outputs) {
    if (deliver_outputs != 0 && deliver_outputs != 1) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    return finalize_native_run(ctx, runtime, deliver_outputs != 0);
}

int simpler_finalize_run(DeviceContextHandle ctx, RuntimeHandle runtime) {
    return simpler_finalize_run_with_delivery(ctx, runtime, 1);
}

int simpler_retry_finalize_run(DeviceContextHandle ctx, RuntimeHandle runtime, int64_t deadline_ns) {
    const auto deadline = UrmaWait::Clock::time_point(std::chrono::nanoseconds(deadline_ns));
    return finalize_native_run(ctx, runtime, false, NativeFinalizeMode::StrongObserve, UrmaWait{deadline}, deadline);
}

int simpler_run(
    DeviceContextHandle ctx, RuntimeHandle runtime, int32_t callable_id, const void *args, const CallConfig *config,
    const NativeRunDescriptor *descriptor
) {
    int rc = simpler_prepare_run(ctx, runtime, callable_id, args, config, descriptor);
    if (rc != 0) return rc;
    rc = simpler_launch_run(ctx, runtime);
    std::optional<UrmaWait> queue_budget;
    if (rc == 0) {
        auto *state = begin_run_operation(ctx, runtime, "simpler_run");
        if (state == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
        rc = wait_native_run(state, queue_budget);
        // Finalization can observe a late CQE within the same queue-drain budget.
        if (rc == SIMPLER_NATIVE_RUN_WAIT_INCOMPLETE) rc = 0;
    }
    const int finalize_rc = finalize_native_run(ctx, runtime, true, NativeFinalizeMode::StrongObserve, queue_budget);
    return finalize_rc != 0 ? finalize_rc : rc;
}

uint64_t get_arena_bank_gm_heap_base_ctx(DeviceContextHandle ctx, uint32_t bank_id) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->arena_bank_gm_heap_base(bank_id);
    } catch (...) {
        return 0;
    }
}

uint64_t get_retained_temp_addr_ctx(DeviceContextHandle ctx, uint32_t slot_id) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->retained_temp_addr(slot_id);
    } catch (...) {
        return 0;
    }
}

int simpler_unregister_callable(DeviceContextHandle ctx, int32_t callable_id) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
        std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
        if (runner->native_runs_outstanding(/*include_caller_owners=*/false)) {
            LOG_ERROR(
                "simpler_unregister_callable: native run must be finalized before mutating the callable registry"
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return runner->unregister_callable(callable_id);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

size_t get_aicpu_dlopen_count(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->aicpu_dlopen_count();
    } catch (...) {
        return 0;
    }
}

size_t get_host_dlopen_count(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->host_dlopen_count();
    } catch (...) {
        return 0;
    }
}

uint32_t get_last_scheduler_runtime_mode(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->last_scheduler_runtime_mode();
    } catch (...) {
        return 0;
    }
}

size_t get_scheduler_mode_publish_count(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->scheduler_mode_publish_count();
    } catch (...) {
        return 0;
    }
}

size_t get_run_stream_set_create_count(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->run_stream_set_create_count();
    } catch (...) {
        return 0;
    }
}

int get_teardown_report(DeviceContextHandle ctx, void *out, size_t out_bytes) {
    if (ctx == NULL || out == nullptr || out_bytes != sizeof(SimplerTeardownReport)) {
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    // The runner is shared across the runtimes built on this platform, so the
    // gate is the runtime's own capability rather than whether a record
    // happens to exist.
    if (teardown_report_supported_impl() == 0) return PTO_RUNTIME_ERR_UNSUPPORTED;
    try {
        // A runner outside the recording scope answers false, which is the
        // difference between "this backend observed nothing" and "a teardown
        // that did nothing".
        return static_cast<DeviceRunnerBase *>(ctx)->copy_teardown_report(static_cast<SimplerTeardownReport *>(out)) ?
                   0 :
                   PTO_RUNTIME_ERR_UNSUPPORTED;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

size_t committed_device_memory_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->committed_device_memory();
    } catch (...) {
        return 0;
    }
}

int simpler_set_workspace_budget_ctx(DeviceContextHandle ctx, uint64_t limit_bytes) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    // Either onboard init entry consumes the request before allocating its
    // internal workspace. Zero denotes no finite budget only on the separate
    // management-only entry.
    if (limit_bytes == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->stage_workspace_management(limit_bytes);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_enable_workspace_management_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->stage_workspace_management(0);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_get_workspace_report_ctx(DeviceContextHandle ctx, SimplerWorkspaceReport *out, size_t out_bytes) {
    if (ctx == NULL || out == NULL) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    // The caller's own sizeof: a module built against a shorter record is
    // refused rather than written past.
    if (out_bytes < sizeof(SimplerWorkspaceReport)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        if (!static_cast<DeviceRunnerBase *>(ctx)->workspace_report(out)) return PTO_RUNTIME_ERR_UNSUPPORTED;
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_enable_automatic_admission_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto *runner = static_cast<DeviceRunnerBase *>(ctx);
    // Nothing to size against: a context whose four workspace regions have no
    // owner cannot tell a proven set from an unproven one, so it keeps the
    // grant it was given rather than reporting a capacity it cannot establish.
    if (!runner->workspace_enabled()) return PTO_RUNTIME_ERR_UNSUPPORTED;
    if (runner->native_runs_outstanding()) return PTO_RUNTIME_ERR_INVALID_STATE;
    try {
        runner->enable_automatic_admission();
        return runner->automatic_admission_enabled() ? 0 : PTO_RUNTIME_ERR_UNSUPPORTED;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

uint32_t simpler_admissible_run_resource_sets_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->admissible_run_resource_sets();
    } catch (...) {
        return 0;
    }
}

int simpler_abort_run_plan_ctx(DeviceContextHandle ctx, uint32_t pipeline_slot, uint64_t run_epoch) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->abort_run_plan(pipeline_slot, run_epoch);
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_set_retain_runs_ctx(DeviceContextHandle ctx, int32_t enabled) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        static_cast<DeviceRunnerBase *>(ctx)->set_retain_runs(enabled != 0);
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_set_dfx_session_ctx(DeviceContextHandle ctx, int32_t enabled) {
    return simpler_set_retain_runs_ctx(ctx, enabled);
}

int simpler_set_retained_epoch_limit_ctx(DeviceContextHandle ctx, int32_t limit) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    if (limit < 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    // Every refusal is decided before the collector is asked to change
    // anything. This runtime's own answer to the joined-diagnostic question is
    // what makes the capacity meaningful: a module with no such backend has
    // nothing to hold three runs for, so it keeps the shipped two rather than
    // reserving storage no run will reach.
    if (joined_diagnostic_launch_supported_impl() == 0) return PTO_RUNTIME_ERR_UNSUPPORTED;
    // The device side of a retained run is its terminal bank, indexed by the
    // pipeline slot, so this module's bank count is the ceiling that matters
    // here rather than whatever the host binding was built against.
    if (limit > PLATFORM_RUN_TERMINAL_BANKS) return PTO_RUNTIME_ERR_UNSUPPORTED;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->set_retained_epoch_limit(static_cast<size_t>(limit)) ?
                   0 :
                   PTO_RUNTIME_ERR_UNSUPPORTED;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int simpler_set_run_resource_grant_ctx(DeviceContextHandle ctx, uint32_t granted) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    if (granted == 0) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->set_run_resource_grant(static_cast<size_t>(granted)) ?
                   0 :
                   PTO_RUNTIME_ERR_UNSUPPORTED;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

uint64_t simpler_diagnostic_credit_generation_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return 0;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->credit_generation();
    } catch (...) {
        // A generation of 0 is "no progress information", which the caller
        // reads as "re-ask next round" — never as progress.
        return 0;
    }
}

int simpler_wait_diagnostic_credit_ctx(DeviceContextHandle ctx, uint64_t seen, int32_t timeout_ms) {
    if (ctx == NULL) return -1;
    try {
        return static_cast<DeviceRunnerBase *>(ctx)->wait_for_credit(seen, timeout_ms);
    } catch (...) {
        // Indistinguishable from cancellation on purpose: both mean "stop
        // waiting on this context", and the caller's next attempt is what
        // decides the run.
        return -1;
    }
}

void simpler_cancel_diagnostic_credit_waits_ctx(DeviceContextHandle ctx) {
    if (ctx == NULL) return;
    try {
        static_cast<DeviceRunnerBase *>(ctx)->cancel_credit_waits();
    } catch (...) {
        // Nothing to report to: this is called on teardown paths whose own
        // outcome is already decided, and the waiters it would have woken are
        // going away regardless.
    }
}

int simpler_flush_diagnostics_ctx(DeviceContextHandle ctx, int32_t timeout_ms, char *error, size_t error_capacity) {
    if (ctx == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    try {
        std::string reason;
        const int budget = timeout_ms > 0 ? timeout_ms : 30000;
        const int rc = static_cast<DeviceRunnerBase *>(ctx)->flush_diagnostics(budget, &reason);
        if (rc != 0 && error != NULL && error_capacity > 0) {
            std::snprintf(error, error_capacity, "%s", reason.c_str());
        }
        return rc;
    } catch (const std::exception &e) {
        if (error != NULL && error_capacity > 0) std::snprintf(error, error_capacity, "%s", e.what());
        return PTO_RUNTIME_ERR_INTERNAL;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

int device_memory_info_ctx(DeviceContextHandle ctx, DeviceMemoryInfo *info) {
    if (ctx == NULL || info == NULL) return PTO_RUNTIME_ERR_INTERNAL;
    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    try {
        int rc = runner->attach_current_thread(runner->device_id());
        if (rc != 0) return rc;

        size_t free_bytes = 0;
        size_t total_bytes = 0;
        aclError acl_rc = aclrtGetMemInfo(ACL_HBM_MEM, &free_bytes, &total_bytes);
        if (acl_rc != ACL_SUCCESS) {
            LOG_ERROR("aclrtGetMemInfo(ACL_HBM_MEM) failed: %d", static_cast<int>(acl_rc));
            ACL_LOG_ERROR_DETAIL(acl_rc);
            return static_cast<int>(acl_rc);
        }
        info->free_bytes = static_cast<uint64_t>(free_bytes);
        info->total_bytes = static_cast<uint64_t>(total_bytes);
        return 0;
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }
}

/* ===========================================================================
 * Kernel-mode lifecycle
 *
 * Init and prepare create context-owned resources on a borrowed device.
 * Launch remains a rejecting stub, so supported() reports 0. Structural
 * argument validation is shared with the simulated components through
 * kernel_entry_validation.h.
 * =========================================================================== */

int simpler_kernel_mode_supported(DeviceContextHandle) { return 0; }

int simpler_kernel_mode_init(
    DeviceContextHandle ctx, int device_id, const uint8_t *aicpu_binary, size_t aicpu_size,
    const uint8_t *aicore_binary, size_t aicore_size, const uint8_t *dispatcher_binary, size_t dispatcher_size,
    const CallConfig *config, uint64_t context_generation
) {
    int rc = validate_kernel_init_args(
        ctx, device_id, aicpu_binary, aicpu_size, aicore_binary, aicore_size, dispatcher_binary, dispatcher_size,
        config, context_generation
    );
    if (rc != 0) return rc;

    // Validate the runtime's resource topology before the irreversible latch.
    // TMR resolves scratch sizes from config; HBG's per-run graph sizes are
    // determined later by host orchestration, on the common bind path.
    try {
        PipelineContract contract{};
        const int contract_rc = build_kernel_pipeline_contract_impl(config, &contract);
        if (contract_rc == PTO_RUNTIME_ERR_UNSUPPORTED) {
            LOG_ERROR("simpler_kernel_mode_init: kernel mode is not supported by this host runtime");
            return contract_rc;
        }
        if (contract_rc != 0) return contract_rc;
        if (!is_valid_pipeline_contract(&contract, SIMPLER_MODE_KERNEL) || !has_serviceable_arena_topology(contract) ||
            !has_serviceable_stream_topology(contract)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    } catch (...) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    DeviceRunnerBase *runner = static_cast<DeviceRunnerBase *>(ctx);
    // A same-mode latch is idempotent, but initialization is not. Reject
    // reuse before replacing executors. The adopted device identity also
    // catches init failures whose resource rollback
    // returned the kernel execution state to New.
    if (runner->device_id() >= 0 || runner->kernel_execution_state().phase() != KernelContextPhase::New) {
        LOG_ERROR("simpler_kernel_mode_init: this context has already been initialized or requires close");
        return PTO_RUNTIME_ERR_INVALID_STATE;
    }
    rc = runner->execution_mode_latch().latch(SIMPLER_MODE_KERNEL);
    if (rc != 0) {
        LOG_ERROR("simpler_kernel_mode_init: incompatible execution-mode latch");
        return rc;
    }

    // The caller's CANN log level is the caller's: unlike simpler_init, this
    // path opens no device context of its own, so it has nothing to level and
    // no standing to change a process-wide setting it does not own.
    try {
        std::vector<uint8_t> aicpu_vec(aicpu_binary, aicpu_binary + aicpu_size);
        std::vector<uint8_t> aicore_vec(aicore_binary, aicore_binary + aicore_size);
        runner->set_executors(std::move(aicpu_vec), std::move(aicore_vec));
        if (dispatcher_binary != NULL && dispatcher_size > 0) {
            std::vector<uint8_t> dispatcher_vec(dispatcher_binary, dispatcher_binary + dispatcher_size);
            runner->set_dispatcher_binary(std::move(dispatcher_vec));
        }
        rc = runner->init_kernel_context(device_id);
    } catch (...) {
        rc = PTO_RUNTIME_ERR_INTERNAL;
    }
    if (rc != 0) {
        runner->kernel_execution_state().poison(rc);
        return rc;
    }
    return 0;
}

int simpler_kernel_mode_prepare_callable(
    DeviceContextHandle ctx, int32_t callable_id, const void *callable, size_t callable_size
) {
    int rc = validate_kernel_prepare_callable_args(ctx, callable_id, callable, callable_size);
    if (rc != 0) return rc;
    rc = validate_kernel_callable_image(callable, callable_size);
    if (rc != 0) return rc;
    auto *runner = static_cast<DeviceRunnerBase *>(ctx);
    std::lock_guard<std::mutex> lock(runner->callable_registration_mutex());
    return prepare_kernel_callable_locked(runner, callable_id, callable, "simpler_kernel_mode_prepare_callable");
}

int simpler_kernel_mode_launch(DeviceContextHandle ctx, int32_t callable_id, const void *args, void *caller_stream) {
    const int rc = validate_kernel_launch_args(ctx, callable_id, args, caller_stream);
    if (rc != 0) return rc;
    LOG_ERROR("simpler_kernel_mode_launch: no live kernel context on this device context");
    return PTO_RUNTIME_ERR_INVALID_STATE;
}

}  // extern "C"
