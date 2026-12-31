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
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "aicore_lifecycle.h"
#include "aicpu_executor.h"
#include "aicpu/abort_aicore_startup.h"
#include "host_build_graph/aicpu/args_dump_service.h"
#include "calendar_task_timing.h"
#include "supervisor.h"
#include "urma_shutdown_drain.h"
#include "aicpu/cache_maintenance.h"
#include "aicpu/chip_swimlane_collector_aicpu.h"
#include "aicpu/device_phase_aicpu.h"
#include "aicpu/device_run_result_aicpu.h"
#include "aicpu/device_run_result_base_aicpu.h"
#include "aicpu/device_time.h"
#include "host_build_graph/runtime_status.h"
#include "task_image_status.h"
#include "runtime.h"
#include "scheduler/scheduler_types.h"
#include "scheduler/scheduler_watchdog.h"
#include "scheduler_timeout.h"
#include "spin_hint.h"

#include "common/run_terminal_accumulator.h"
#include "common/unified_log.h"
#include "comm/ccu/ccu_ready.h"

// Register-based communication
#include "aicpu/platform_aicpu_affinity.h"
#include "aicpu/platform_regs.h"
#include "common/platform_config.h"
#include "common/memory_barrier.h"
#include "utils/thread_completion_gate.h"

static AicpuExecutor g_aicpu_executor;

static bool arm_calendar_sample(simpler::percounter::PercounterControl *control) {
    using namespace simpler::percounter;
    const auto base = control->calendar_sample_base;
    if (!base) return true;
    if (calendar_capacity(control) < sizeof(CalendarHeader)) return false;
    const auto *header = calendar_header_at(control);
    cache_invalidate_range(header, sizeof(*header));
    if (!calendar_sample_region(base, header->sample_bytes)) return false;
    aicpu_arm_success_flag(&reinterpret_cast<CalendarSampleHeader *>(base)->complete);
    return true;
}

extern "C" __attribute__((visibility("default"))) void aicpu_reset_execution_entry() {
    g_aicpu_executor.aicore_lifecycle_.begin_native_entry_reset();
    g_aicpu_executor.reset_entry_state();
}

// HBG orchestration handles belong to the host. Per-run deinit releases its
// device execution state, so cold close has no persistent callable to destroy.
extern "C" int32_t aicpu_release_callables() {
    if (g_aicpu_executor.init_done_.load(std::memory_order_acquire)) return -1;
    g_aicpu_executor.aicore_lifecycle_.reset_teardown_gate_history();
    return 0;
}

static UrmaDrainState finish_urma_queues(Runtime *runtime, bool cores_retired, bool control_bound) {
    // Until packet binding succeeds the workspace may still name the previous run's queues.
    if (!control_bound && runtime && runtime->dev.scheduler_bootstrap.packet_calendar_offset)
        return UrmaDrainState::READY;
    auto *control = simpler::percounter::percounter_control(runtime);
    if (control == nullptr || control->urma.count == 0) return UrmaDrainState::READY;
    return simpler::percounter::drain_urma_on_shutdown(*control, scheduler_timeout_cycles(), cores_retired);
}

template <typename Predicate>
static bool wait_with_scheduler_timeout(Predicate predicate) {
    const uint64_t start = get_sys_cnt_aicpu();
    const uint64_t timeout_cycles = scheduler_timeout_cycles();
    while (!predicate()) {
        if (scheduler_watchdog_expired(start, get_sys_cnt_aicpu(), timeout_cycles)) return false;
        SPIN_WAIT_HINT();
    }
    return true;
}

static void record_lifecycle_timeout(Runtime *runtime, const char *site) {
    if (runtime != nullptr) latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::TIMEOUT);
    LOG_ERROR("A5 HBG AICore lifecycle timeout at %s", site);
}

static int32_t
join_retirement_barrier(Runtime *runtime, std::atomic<int32_t> &arrived, int32_t participants, int32_t run_rc) {
    arrived.fetch_add(1, std::memory_order_acq_rel);
    if (!wait_with_scheduler_timeout([&] {
            return arrived.load(std::memory_order_acquire) >= participants;
        })) {
        record_lifecycle_timeout(runtime, "retirement barrier");
        if (run_rc == 0) return -SIMPLER_ERROR_SCHEDULER_TIMEOUT;
    }
    return run_rc;
}

template <typename Predicate>
static void join_initialization_phase(Runtime *runtime, Predicate predicate, std::atomic<bool> &failed) {
    if (wait_with_scheduler_timeout(predicate)) return;
    record_lifecycle_timeout(runtime, "initialization barrier");
    failed.store(true, std::memory_order_release);
    // Phase owners may still write lifecycle state. Retirement and destruction
    // require their completion even when the run has already failed.
    while (!predicate())
        SPIN_WAIT_HINT();
}

static int32_t read_runtime_status(Runtime *runtime) {
    if (runtime == nullptr) return 0;
    auto *error_code = task_image_error_code(runtime->get_gm_sm_ptr());
    if (error_code == nullptr) return 0;
    int32_t sched_error_code = error_code->load(std::memory_order_acquire);
    return runtime_status_from_error_code(sched_error_code);
}

// ===== AicpuExecutor Method Implementations =====

void AicpuExecutor::try_initialize_counters(Runtime *runtime) {
    if (counter_init_.load(std::memory_order_relaxed) != CounterInit::Pending) return;
    auto pending = CounterInit::Pending;
    if (!counter_init_.compare_exchange_strong(
            pending, CounterInit::Running, std::memory_order_acquire, std::memory_order_relaxed
        ))
        return;
    auto *control = simpler::percounter::percounter_control(runtime);
    simpler::percounter::initialize_calendar_counters(control, 0, control->table_task_count);
    counter_init_.store(CounterInit::Idle, std::memory_order_release);
}

bool AicpuExecutor::early_graph_idle_step(Runtime *runtime, int32_t tidx, int32_t nthreads) {
    const int32_t early_state = early_graph_state_.load(std::memory_order_acquire);
    if (tidx < 0 || tidx >= PLATFORM_MAX_AICPU_THREADS || nthreads < 1 || nthreads > PLATFORM_MAX_AICPU_THREADS ||
        tidx >= nthreads)
        return false;
    auto &thread_state = early_graph_threads_[tidx];
    if (early_state == kEarlyStatic) {
        if (thread_state.partition_done) return false;
        thread_state.partition_done = true;
        if (init_failed_.load(std::memory_order_acquire)) return false;
        auto *control = simpler::percounter::percounter_control(runtime);
        if (control == nullptr) return false;
        const auto &calendar = *simpler::percounter::calendar_header_at(control);
        bool wrote_any = false;
        const bool ok =
            simpler::percounter::validate_calendar_barrier_table_partition(control, calendar, tidx, nthreads) &&
            simpler::percounter::percounter_reset_calendar_notifications_partition(
                calendar, tidx, nthreads, &wrote_any
            );
        if (wrote_any) wmb();
        if (!ok) early_graph_invalid_.store(true, std::memory_order_release);
        return true;
    }
    if (early_state != kEarlyGraph) return false;
    const int32_t early_workers = nthreads > 1 ? nthreads - 1 : 1;
    const int32_t early_idx = nthreads > 1 ? tidx - 1 : 0;
    if (early_idx < 0 || early_idx >= early_workers) return false;
    if (init_failed_.load(std::memory_order_acquire)) {
        if (!thread_state.partition_done) {
            thread_state.partition_done = true;
            early_bootstrap_arrived_.fetch_add(1, std::memory_order_acq_rel);
        }
        return false;
    }
    auto *control = simpler::percounter::percounter_control(runtime);
    auto *timing = simpler::percounter::percounter_aicpu_timing(control, tidx);
    if (!thread_state.partition_done) {
        thread_state.partition_done = true;
        if (timing != nullptr && thread_state.start_cycles == 0) thread_state.start_cycles = get_sys_cnt_aicpu();
        bool orders_ready = false;
        if (!simpler::percounter::prepare_calendar_graph_bootstrap_partition(
                control, early_idx, early_workers, &orders_ready, &thread_state.bytes_written
            ))
            early_graph_invalid_.store(true, std::memory_order_release);
        if (orders_ready) early_orders_ready_.store(true, std::memory_order_release);
        if (timing != nullptr) thread_state.end_cycles = get_sys_cnt_aicpu();
        early_bootstrap_arrived_.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
    // Lane and order preparation are independent. Graph relocation can already
    // read and update an outer counter before the handshake barrier.
    if (counter_init_.load(std::memory_order_acquire) != CounterInit::Idle ||
        (early_bootstrap_arrived_.load(std::memory_order_acquire) < early_workers &&
         !early_orders_ready_.load(std::memory_order_acquire)) ||
        early_graph_invalid_.load(std::memory_order_acquire) || init_failed_.load(std::memory_order_acquire))
        return false;
    const auto &header = *simpler::percounter::calendar_header_at(control);
    auto &progress = *simpler::percounter::percounter_region<simpler::percounter::PercounterGraphPrepare>(
        control, control->graph_prepare_offset
    );
    if (simpler::percounter::calendar_start_ready(control, header, progress)) return false;
    if (timing != nullptr && thread_state.start_cycles == 0) thread_state.start_cycles = get_sys_cnt_aicpu();
    const bool active = simpler::percounter::calendar_graph_prepare_step(
        runtime, control, tidx, &thread_state.tasks_prepared, &thread_state.bytes_written,
        simpler::percounter::CalendarPreparePhase::STARTUP
    );
    if (timing != nullptr) thread_state.end_cycles = get_sys_cnt_aicpu();
    return active;
}

void AicpuExecutor::flush_early_graph_timing(Runtime *runtime, int32_t tidx) {
    if (tidx < 0 || tidx >= PLATFORM_MAX_AICPU_THREADS) return;
    auto *control = simpler::percounter::percounter_control(runtime);
    auto *timing = simpler::percounter::percounter_aicpu_timing(control, tidx);
    if (timing == nullptr) return;
    const auto &state = early_graph_threads_[tidx];
    timing->graph_prepare_start_cycles = state.start_cycles;
    timing->graph_prepare_end_cycles = state.end_cycles;
    timing->graph_tasks_prepared = state.tasks_prepared;
    timing->calendar_bytes_written = state.bytes_written;
    cache_flush_range(timing, sizeof(*timing));
}

void AicpuExecutor::reset_early_graph_state() {
    calendar_control_bound_ = false;
    counter_init_.store(CounterInit::Idle, std::memory_order_relaxed);
    graph_assembly_arrived_.store(0, std::memory_order_relaxed);
    early_bootstrap_arrived_.store(0, std::memory_order_relaxed);
    early_graph_state_.store(0, std::memory_order_relaxed);
    early_orders_ready_.store(false, std::memory_order_relaxed);
    early_graph_invalid_.store(false, std::memory_order_relaxed);
    graph_prepare_initialized_.store(false, std::memory_order_relaxed);
    for (int32_t i = 0; i < PLATFORM_MAX_AICPU_THREADS; ++i)
        early_graph_threads_[i] = {};
    prepare_graphs_ = false;
    need_sync_prepare_calendar_ = false;
}

void AicpuExecutor::prepare_calendar(Runtime *runtime, int32_t tidx, int32_t nthreads) {
    if (tidx < 0 || tidx >= PLATFORM_MAX_AICPU_THREADS) return;
    using namespace simpler::percounter;
    auto *control = percounter_control(runtime);
    auto &progress = *percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
    const auto &calendar = *calendar_header_at(control);
    auto *timing = percounter_aicpu_timing(control, tidx);
    const auto &early = early_graph_threads_[tidx];
    if (timing != nullptr)
        timing->graph_prepare_start_cycles = early.start_cycles != 0 ? early.start_cycles : get_sys_cnt_aicpu();
    if (early_graph_state_.load(std::memory_order_acquire) == kEarlyNone &&
        !percounter_reset_calendar_notifications_partition(calendar, tidx, nthreads))
        init_failed_.store(true, std::memory_order_release);
    uint64_t tasks = 0;
    uint64_t written = 0;
    if (!wait_with_scheduler_timeout([&] {
            if (init_failed_.load(std::memory_order_acquire) || calendar_prepare_failed(progress) ||
                calendar_start_ready(control, calendar, progress))
                return true;
            (void)calendar_graph_prepare_step(runtime, control, tidx, &tasks, &written, CalendarPreparePhase::STARTUP);
            return init_failed_.load(std::memory_order_acquire) || calendar_prepare_failed(progress) ||
                   calendar_start_ready(control, calendar, progress);
        })) {
        record_lifecycle_timeout(runtime, "calendar initial graph prepare");
        init_failed_.store(true, std::memory_order_release);
    }
    if (timing != nullptr) {
        timing->graph_tasks_prepared = early.tasks_prepared + tasks;
        timing->calendar_bytes_written = early.bytes_written + written;
        timing->graph_prepare_end_cycles = get_sys_cnt_aicpu();
        cache_flush_range(timing, sizeof(*timing));
    }
    if (calendar_prepare_failed(progress)) init_failed_.store(true, std::memory_order_release);
    wmb();
    graph_assembly_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (early_graph_state_.load(std::memory_order_acquire) != kEarlyGraph ||
        init_failed_.load(std::memory_order_acquire)) {
        join_initialization_phase(
            runtime,
            [&] {
                return graph_assembly_arrived_.load(std::memory_order_acquire) == nthreads;
            },
            init_failed_
        );
    }
    if (tidx != 0 || !init_failed_.load(std::memory_order_acquire)) return;
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    (void)percounter_report_graph_prepare_error(progress, header);
}

// Validate the entire capture layout once, before binding any task or releasing START.
static bool valid_dump_image(simpler::percounter::PercounterControl *control) {
    using namespace simpler::percounter;
    const auto offset = control->args_dump_offset;
    if (offset < sizeof(*control) || offset % alignof(SchedulerArgsDumpHeader) || offset > control->image_bytes ||
        sizeof(SchedulerArgsDumpHeader) > control->image_bytes - offset)
        return false;
    const auto *image = percounter_region<SchedulerArgsDumpHeader>(control, offset);
    cache_invalidate_range(image, sizeof(*image));
    rmb();
    SchedulerArgsDumpLayout layout{};
    return image->selected_count && image->initialized_count == image->selected_count &&
           image->total_size <= control->image_bytes - offset &&
           scheduler_args_dump_plan_layout(
               image->task_count, image->selected_count, image->worker_count, true, &layout, image->metadata_bytes
           ) &&
           layout.total_size == image->total_size && layout.metadata_offset == image->metadata_offset &&
           layout.task_indices_offset == image->task_indices_offset && layout.tasks_offset == image->tasks_offset &&
           layout.requests_offset == image->requests_offset &&
           layout.acknowledgements_offset == image->acknowledgements_offset &&
           layout.observed_ticks_offset == image->observed_ticks_offset &&
           layout.pending_workers_offset == image->pending_workers_offset;
}

// RTS has already relocated ordinary vectors. Relocated Graph shells bind on
// their materialization owner; ArgsDump references and launches beyond the RTS
// table limit still bind eagerly before START.
static bool bind_packet_arguments(Runtime *runtime, simpler::percounter::PercounterControl *control) {
    using namespace simpler::percounter;
    auto *header = static_cast<SharedMemoryHeader *>(runtime->get_gm_sm_ptr());
    const bool direct = runtime->dev.image_section.bytes != 0 && runtime->dev.host_total_tasks > 0;
    const bool relocated = control->argument_base_field != 0;
    const uint64_t fallback_words = control->fallback_argument_words;
    if (header == nullptr) return !direct && !relocated && !fallback_words;
    if (reinterpret_cast<uintptr_t>(header) % alignof(SharedMemoryHeader)) return false;
    cache_invalidate_range(header, sizeof(*header));
    const auto *tasks = header->tasks.initial_storage;
    if (tasks == nullptr) return !direct && !relocated && !fallback_words;
    if (relocated && control->argument_base_field != reinterpret_cast<uint64_t>(&header->tasks.initial_storage))
        return false;
    const uint64_t count = control->graph_storage_count;
    const uint64_t calendar = runtime->dev.scheduler_bootstrap.packet_calendar_offset;
    const uint64_t bytes = calendar ? calendar : runtime->dev.sm_image_bytes;
    const uint64_t shell_slots = control->graph_invocation_count;
    const uint64_t working_bytes = calendar_working_bytes(shell_slots, fallback_words);
    if (header->tasks.total_tasks != runtime->dev.host_total_tasks ||
        count != static_cast<uint64_t>(runtime->dev.host_total_tasks) || bytes < sizeof(*header) ||
        calendar > runtime->dev.sm_image_bytes ||
        bytes - sizeof(*header) > UINTPTR_MAX - reinterpret_cast<uintptr_t>(tasks) ||
        reinterpret_cast<uintptr_t>(tasks) % alignof(ChipTaskStorage) ||
        count > (bytes - sizeof(*header)) / sizeof(*tasks) || shell_slots > count || (relocated && fallback_words) ||
        working_bytes == 0 || working_bytes > runtime->dev.scheduler_bootstrap.packet_working_bytes ||
        working_bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(header) ||
        control->graph_storage_address != reinterpret_cast<uint64_t>(header + 1))
        return false;
    if (relocated && !control->args_dump_offset) return true;
    if (control->args_dump_offset && !valid_dump_image(control)) return false;
    auto *shells = reinterpret_cast<ChipTaskStorage *>(header + 1);
    uint64_t shell_index = 0;
    auto *arguments = reinterpret_cast<uint64_t *>(shells + shell_slots);
    const auto pool_base = reinterpret_cast<uintptr_t>(tasks + count);
    const auto pool_bytes = bytes - sizeof(*header) - count * sizeof(*tasks);
    KernelArgumentPool pool{fallback_words};
    cache_invalidate_range(tasks, bytes - sizeof(*header));
    for (uint64_t i = 0; i < count; ++i) {
        const auto &source = tasks[i];
        if (source.slot.task_kind == TaskKind::GRAPH) {
            if (shell_index == shell_slots || !valid_packet_arguments(pool_base, pool_bytes, source.payload))
                return false;
            bind_calendar_graph_shell(shells[shell_index++], source);
        } else if (!relocated && !source.slot.active_mask.is_empty()) {
            if (!valid_packet_arguments(pool_base, pool_bytes, source.payload) ||
                !bind_calendar_launch_arguments(pool, arguments, source))
                return false;
        }
        if (control->args_dump_offset && !bind_calendar_args_dump_child(
                                             percounter_region<void>(control, control->args_dump_offset), i, tasks[i],
                                             reinterpret_cast<const uint8_t *>(tasks) - sizeof(*header), bytes
                                         ))
            return false;
    }
    if (!pool.full() || shell_index != shell_slots) return false;
    cache_flush_range(shells, working_bytes - sizeof(*header));
    wmb();
    return true;
}

// The restoring callback owns the packet until all callbacks retire. Before
// admission only invocation-private workspace can be touched, not notifications
// or AICore registers. The affinity gate publishes this work to every survivor.
void aicpu_prepare_calendar_launch(Runtime *runtime) {
    const int32_t nthreads = runtime->dev.aicpu_thread_num;
    if (nthreads <= 0 || nthreads > PLATFORM_MAX_AICPU_THREADS || g_aicpu_executor.args_dump_services_ != nullptr)
        return;
    g_aicpu_executor.prepare_calendar_launch(runtime, true);
}

// Callback zero owns rejection before any scheduler can enter init().
// A failed binding leaves stale workspace, so only drain after a successful bind.
void aicpu_finish_rejected_calendar_launch(Runtime *runtime, bool cores_retired) {
    if (g_aicpu_executor.calendar_control_bound_) (void)finish_urma_queues(runtime, cores_retired, true);
}

void AicpuExecutor::prepare_calendar_launch(Runtime *runtime, bool at_entry) {
    using namespace simpler::percounter;
    auto *control = percounter_control(runtime);
    if (control == nullptr) return;
    if (!calendar_control_bound_ && !bind_calendar_launch(runtime, control)) {
        latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::INVALID_ARGUMENTS);
        init_failed_.store(true, std::memory_order_release);
        early_graph_state_.store(kEarlyInvalid, std::memory_order_release);
        return;
    }
    // Cancellation may drain only the current invocation, even before START.
    calendar_control_bound_ = true;
    cache_invalidate_range(control, sizeof(*control));
    if (at_entry) {
        // Eager task and ArgsDump binding belongs to the admitted leader.
        if (!control->argument_base_field || control->args_dump_offset) return;
    }
    if (control->packet_counter_inputs != 0) counter_init_.store(CounterInit::Pending, std::memory_order_release);
    if (valid_calendar_graph_prepare_region(control)) {
        auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
        clear_calendar_graph_prepare_error(*prepare);
    }
    int32_t early_state = kEarlyNone;
    if (!arm_calendar_sample(control) || !bind_packet_arguments(runtime, control)) {
        init_failed_.store(true, std::memory_order_release);
        early_state = kEarlyInvalid;
    } else if (control->graph_invocation_count != 0 && control->args_dump_offset == 0) {
        early_state = validate_calendar_graph_header(runtime, control) ? kEarlyGraph : kEarlyInvalid;
        if (early_state == kEarlyGraph) {
            graph_prepare_initialized_.store(true, std::memory_order_release);
            // With a dedicated order partition, the entry owner can validate
            // it without touching any lane or claiming a Graph execution.
            const int32_t workers = runtime->dev.aicpu_thread_num - 1;
            if (at_entry && workers >= 3) {
                bool ready = false;
                if (!prepare_calendar_graph_bootstrap_partition(control, workers - 1, workers, &ready))
                    early_state = kEarlyInvalid;
                else {
                    early_graph_threads_[workers].partition_done = true;
                    early_orders_ready_.store(ready, std::memory_order_release);
                    early_bootstrap_arrived_.store(1, std::memory_order_release);
                }
            }
        }
    } else if (control->graph_invocation_count == 0 && validate_calendar_static_header(runtime, control)) {
        early_state = kEarlyStatic;
    }
    early_graph_state_.store(early_state, std::memory_order_release);
}

int32_t AicpuExecutor::init(Runtime *runtime) {
    if (runtime == nullptr) {
        LOG_ERROR("runtime is nullptr");
        return -1;
    }

    // All AICPU threads enter init. The per-core AICore handshake is the
    // dominant preamble cost (serial MMIO, ~217 µs of ~283 µs for 72 cores), so
    // it is parallelized: the leader (tidx 0) does the shared setup, every
    // thread handshakes a disjoint slice of cores, then the leader finishes init
    // across two barriers: discovery precedes configuration, and all register
    // releases precede init completion.
    int32_t nthreads = runtime->dev.aicpu_thread_num;
    if (nthreads == 0) nthreads = 1;
    if (nthreads < 1 || nthreads > PLATFORM_MAX_AICPU_THREADS) {
        LOG_ERROR("Invalid aicpu_thread_num: %d", nthreads);
        int32_t callback = platform_aicpu_affinity_thread_idx();
        if (callback < 0) callback = hs_thread_seq_.fetch_add(1, std::memory_order_acq_rel);
        if (callback == 0) {
            aicore_lifecycle_.reset_teardown_gate_history();
            latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::INVALID_ARGUMENTS);
            const int32_t shutdown_rc = abort_aicore_startup(runtime, get_platform_regs());
            terminal_.record_participant(-SIMPLER_ERROR_INVALID_ARGS, shutdown_rc);
            (void)finish_urma_queues(runtime, shutdown_rc == 0, false);
            terminal_publisher_.take(run_terminal_select(false, read_runtime_status(runtime), terminal_), nullptr, 0);
            handoff_run_terminal();
        }
        return -SIMPLER_ERROR_INVALID_ARGS;
    }
    // Each thread needs a distinct index in [0, nthreads) to pick the leader and
    // partition the cores. Onboard the gate filter assigns it (exec_idx); sim's
    // gate does not, so platform_aicpu_affinity_thread_idx() is -1 here for every
    // thread — hand those a distinct index from a counter (mirrors run()'s
    // thread_idx_++ fallback) instead of collapsing them all to leader 0, which
    // would run pre_/post_handshake_init on every thread and race the shared
    // lifecycle state. Exactly nthreads threads reach init (the gate drops the
    // rest), so the counter yields a gap-free [0, nthreads).
    int32_t tidx = platform_aicpu_affinity_thread_idx();
    if (tidx < 0) tidx = hs_thread_seq_.fetch_add(1, std::memory_order_acq_rel);
    // A thread whose index still falls outside [0, nthreads) owns no core slice:
    // handshake_partition would compute lo/hi past cores_total_num_ and index
    // all_handshakes[]/core_exec_states_ out of bounds. Reject it here (mirrors
    // the bounds guard already in run()). Fail only this thread and do NOT set
    // init_failed_ — that would make the valid peers abort before their
    // hs_arrived_ increment and hang the leader at the barrier below.
    if (tidx >= nthreads) {
        LOG_ERROR("AICPU affinity thread idx %d out of range [0,%d) in init", tidx, nthreads);
        return -1;
    }
    const bool is_leader = (tidx == 0);

    if (is_leader) {
        LOG_INFO("AicpuExecutor: Initializing");
        args_dump_services_allocated_this_init_ = false;
        if (args_dump_services_ != nullptr) init_failed_.store(true, std::memory_order_release);
        // The 0 → 1 fixup already applied above.
        aicpu_thread_num_ = nthreads;

        hs_arrived_.store(0, std::memory_order_relaxed);
        hs_release_arrived_.store(0, std::memory_order_relaxed);
        if (!init_failed_.load(std::memory_order_acquire) &&
            early_graph_state_.load(std::memory_order_acquire) == kEarlyNone)
            prepare_calendar_launch(runtime, false);

        const uint64_t ready_start = get_sys_cnt_aicpu();
        const int ready_rc = simpler::ccu::wait_local_ready(
            runtime->dev.ccu_workspace_addr,
            [ready_start] {
                return get_sys_cnt_aicpu() - ready_start > PLATFORM_PROF_SYS_CNT_FREQ * uint64_t{10};
            },
            [] {
                SPIN_WAIT_HINT();
            }
        );
        if (ready_rc != 0) {
            LOG_ERROR("Local CCU READY initialization failed: %d", ready_rc);
            init_failed_.store(true, std::memory_order_release);
        }

        if (aicore_lifecycle_.pre_handshake_init(runtime, aicpu_thread_num_, get_platform_regs()) != 0) {
            init_failed_.store(true, std::memory_order_release);
        }
        // Cover single-thread launches and late helpers. Either owner finishes
        // before contributing to hs_arrived_, including on rejected launches.
        try_initialize_counters(runtime);
        hs_setup_done_.store(true, std::memory_order_release);
    } else {
        join_initialization_phase(
            runtime,
            [this, runtime, tidx, nthreads] {
                if (hs_setup_done_.load(std::memory_order_acquire)) return true;
                // The order worker is free to initialize counters while its
                // peers assemble lanes. The leader covers an absent helper.
                if (tidx + 1 == nthreads || !early_orders_ready_.load(std::memory_order_acquire))
                    try_initialize_counters(runtime);
                if (hs_setup_done_.load(std::memory_order_acquire)) return true;
                (void)early_graph_idle_step(runtime, tidx, nthreads);
                return hs_setup_done_.load(std::memory_order_acquire);
            },
            init_failed_
        );
    }

    // All threads: handshake this thread's slice of cores in parallel.
    if (hs_setup_done_.load(std::memory_order_acquire)) {
        if (aicore_lifecycle_.core_count() > 0) {
            const auto idle_callback = [](void *ctx, Runtime *rt, int32_t thread, int32_t threads) {
                return static_cast<AicpuExecutor *>(ctx)->early_graph_idle_step(rt, thread, threads);
            };
            aicore_lifecycle_.handshake_partition(runtime, tidx, nthreads, idle_callback, this);
        }
        const int32_t early_state = early_graph_state_.load(std::memory_order_acquire);
        if (early_state == kEarlyStatic && !early_graph_threads_[tidx].partition_done) {
            (void)early_graph_idle_step(runtime, tidx, nthreads);
        } else if (nthreads == 1 && early_state == kEarlyGraph && !early_graph_threads_[0].partition_done) {
            (void)early_graph_idle_step(runtime, 0, 1);
        }
    }

    // Barrier 1: every thread discovers its core slice before the leader builds
    // and publishes the topology-dependent execution configuration.
    hs_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (is_leader) {
        join_initialization_phase(
            runtime,
            [this, nthreads] {
                return hs_arrived_.load(std::memory_order_acquire) >= nthreads;
            },
            init_failed_
        );
        completion_gate_.reset();
        if (aicore_lifecycle_.validate_discovery() != 0 || !schedules_on_aicore(runtime)) {
            LOG_ERROR("A5 HBG: invalid scheduler bootstrap");
            latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::INVALID_ARGUMENTS);
            init_failed_.store(true, std::memory_order_release);
        }
        if (!init_failed_.load(std::memory_order_acquire) &&
            (post_handshake_init(runtime) != 0 || aicore_lifecycle_.initialize_pmu(runtime) != 0)) {
            init_failed_.store(true, std::memory_order_release);
        }
        if (!init_failed_.load(std::memory_order_acquire)) {
            auto *control = simpler::percounter::percounter_control(runtime);
            if (control != nullptr && control->args_dump_offset != 0) {
                auto *dump_image = simpler::percounter::percounter_region<void>(control, control->args_dump_offset);
                if (!bind_args_dump_recording(dump_image)) init_failed_.store(true, std::memory_order_release);
                args_dump_services_ = new (std::nothrow) ResidentArgsDumpService[nthreads];
                if (args_dump_services_ == nullptr) init_failed_.store(true, std::memory_order_release);
                else {
                    args_dump_service_count_ = nthreads;
                    args_dump_services_allocated_this_init_ = true;
                    for (int32_t thread = 0; thread < nthreads; ++thread)
                        if (!args_dump_services_[thread].initialize(dump_image, thread, nthreads))
                            init_failed_.store(true, std::memory_order_release);
                }
            }
        }
        const bool early_graph_ok = early_graph_state_.load(std::memory_order_acquire) == kEarlyGraph;
        if (!init_failed_.load(std::memory_order_acquire) && early_graph_ok) {
            const int32_t early_workers = nthreads > 1 ? nthreads - 1 : 1;
            join_initialization_phase(
                runtime,
                [this, early_workers] {
                    return early_bootstrap_arrived_.load(std::memory_order_acquire) >= early_workers;
                },
                init_failed_
            );
            if (early_graph_invalid_.load(std::memory_order_acquire)) {
                LOG_ERROR("A5 HBG calendar: invalid execution image or worker topology");
                init_failed_.store(true, std::memory_order_release);
            }
        }
        auto *control = simpler::percounter::percounter_control(runtime);
        prepare_graphs_ =
            !init_failed_.load(std::memory_order_acquire) && control != nullptr && control->graph_invocation_count != 0;
        bool defer_prepare_to_run = false;
        if (prepare_graphs_ && early_graph_ok) {
            const auto &calendar = *simpler::percounter::calendar_header_at(control);
            const auto &progress = *simpler::percounter::percounter_region<simpler::percounter::PercounterGraphPrepare>(
                control, control->graph_prepare_offset
            );
            defer_prepare_to_run = simpler::percounter::calendar_start_ready(control, calendar, progress);
        }
        need_sync_prepare_calendar_ = prepare_graphs_ && !defer_prepare_to_run;
        graph_assembly_arrived_.store(0, std::memory_order_relaxed);
        hs_config_done_.store(true, std::memory_order_release);
    } else {
        join_initialization_phase(
            runtime,
            [this, runtime, tidx, nthreads] {
                if (hs_config_done_.load(std::memory_order_acquire)) return true;
                (void)early_graph_idle_step(runtime, tidx, nthreads);
                return hs_config_done_.load(std::memory_order_acquire);
            },
            init_failed_
        );
    }

    if (need_sync_prepare_calendar_) prepare_calendar(runtime, tidx, nthreads);
    else if (prepare_graphs_) flush_early_graph_timing(runtime, tidx);

    // Only the leader can publish START. A follower timing out concurrently
    // must not issue EXIT before that publication or skip the late-reader ACK.
    if (is_leader) {
        const bool start = !init_failed_.load(std::memory_order_acquire);
        if (start) publish_partition(runtime, tidx, nthreads);
        start_decision_.store(start ? StartDecision::Started : StartDecision::Cancelled, std::memory_order_release);
    }
    StartDecision decision;
    while ((decision = start_decision_.load(std::memory_order_acquire)) == StartDecision::Pending)
        SPIN_WAIT_HINT();
    const bool started = decision == StartDecision::Started;
    int32_t shutdown_rc = aicore_lifecycle_.release_partition(runtime, tidx, started);
    if (shutdown_rc != 0) {
        init_failed_.store(true, std::memory_order_release);
    }

    // Barrier 2: init cannot return until every successful slice is released,
    // or every failed slice has acknowledged EXIT.
    hs_release_arrived_.fetch_add(1, std::memory_order_acq_rel);
    if (is_leader) {
        join_initialization_phase(
            runtime,
            [this, nthreads] {
                return hs_release_arrived_.load(std::memory_order_acquire) >= nthreads;
            },
            init_failed_
        );
        init_done_.store(true, std::memory_order_release);
        if (!init_failed_.load(std::memory_order_acquire)) LOG_INFO("AicpuExecutor: Init complete");
    } else {
        // The leader owns the final failure decision. Participants acquire it
        // without introducing another failure after a peer enters run().
        while (!init_done_.load(std::memory_order_acquire))
            SPIN_WAIT_HINT();
    }
    if (init_failed_.load(std::memory_order_acquire)) {
        if (started) {
            aicore_lifecycle_.signal_shutdown_partition(tidx);
            shutdown_rc = aicore_lifecycle_.finish_shutdown_partition(tidx, runtime);
        }
        return finish_failed_init(runtime, shutdown_rc);
    }
    return 0;
}

int32_t AicpuExecutor::finish_failed_init(Runtime *runtime, int32_t shutdown_rc) {
    if (schedules_on_aicore(runtime) && (!runtime->dev.scheduler_bootstrap.packet_calendar_offset ||
                                         start_decision_.load(std::memory_order_acquire) == StartDecision::Started))
        (void)settle_run_error(runtime);
    latch_task_image_error(runtime->get_gm_sm_ptr(), SchedulerGraphResult::INVALID_ARGUMENTS);
    const int32_t header_status = read_runtime_status(runtime);
    const int32_t init_rc = header_status != 0 ? header_status : -SIMPLER_ERROR_INVALID_ARGS;
    terminal_.record_participant(init_rc, shutdown_rc);
    const int32_t nthreads = aicpu_thread_num_;
    const bool last = init_failure_arrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads;
    if (last) {
        (void)finish_urma_queues(runtime, aicore_lifecycle_.cores_retired(), calendar_control_bound_);
        terminal_publisher_.take(run_terminal_select(false, header_status, terminal_), nullptr, 0);
        if (args_dump_services_allocated_this_init_ && aicore_lifecycle_.cores_retired()) {
            for (int32_t thread = 0; thread < args_dump_service_count_; ++thread)
                args_dump_services_[thread].stop();
            if (args_dump_services_stopped()) {
                delete[] args_dump_services_;
                args_dump_services_ = nullptr;
                args_dump_service_count_ = 0;
                args_dump_services_allocated_this_init_ = false;
            }
        }
        (void)aicore_lifecycle_.settle_run_diagnostics(runtime, false);
        aicore_lifecycle_.deinit();
        completion_gate_.reset_relaxed();
        terminal_.reset_relaxed();
        shutdown_ready_.store(false, std::memory_order_relaxed);
        shutdown_signaled_.store(0, std::memory_order_relaxed);
        retirement_arrived_.store(0, std::memory_order_relaxed);
        parallel_urma_drained_ = false;
        run_status_.store(0, std::memory_order_relaxed);
        init_done_.store(false, std::memory_order_relaxed);
        hs_setup_done_.store(false, std::memory_order_relaxed);
        hs_config_done_.store(false, std::memory_order_relaxed);
        start_decision_.store(StartDecision::Pending, std::memory_order_relaxed);
        hs_arrived_.store(0, std::memory_order_relaxed);
        hs_release_arrived_.store(0, std::memory_order_relaxed);
        hs_thread_seq_.store(0, std::memory_order_relaxed);
        thread_idx_.store(0, std::memory_order_relaxed);
        aicpu_thread_num_ = 0;
        init_failure_arrived_.store(0, std::memory_order_relaxed);
        reset_early_graph_state();
        init_failed_.store(false, std::memory_order_release);
        handoff_run_terminal();
    } else if (!wait_with_scheduler_timeout([this] {
                   return !init_failed_.load(std::memory_order_acquire);
               })) {
        record_lifecycle_timeout(runtime, "initialization barrier");
    }
    return init_rc;
}

int32_t AicpuExecutor::run(Runtime *runtime) {
    int32_t affinity_exec_idx = platform_aicpu_affinity_thread_idx();
    int32_t thread_idx = (affinity_exec_idx >= 0) ? affinity_exec_idx : (thread_idx_++);
    if (thread_idx < 0 || thread_idx >= aicpu_thread_num_ || thread_idx >= PLATFORM_MAX_AICPU_THREADS) {
        LOG_ERROR(
            "Thread index %d out of bounds (active=%d max=%d exec_idx=%d)", thread_idx, aicpu_thread_num_,
            PLATFORM_MAX_AICPU_THREADS, affinity_exec_idx
        );
        return -1;
    }
    int32_t run_rc = 0;
    int32_t shutdown_rc = 0;
    auto *control = simpler::percounter::percounter_control(runtime);
    const bool parallel_urma = control != nullptr && control->urma.count != 0 && aicpu_thread_num_ > 1;
    if (can_retire_without_supervisor(runtime)) {
        run_oneshot_partition(runtime, thread_idx, parallel_urma, &run_rc, &shutdown_rc);
    } else {
        const bool broadcast_exit = aicore_lifecycle_.uses_lifecycle_broadcast();
        if (thread_idx == aicpu_thread_num_ - 1) {
            run_status_.store(supervise(runtime, thread_idx), std::memory_order_release);
            if (broadcast_exit) aicore_lifecycle_.signal_shutdown_partition(thread_idx);
            shutdown_ready_.store(true, std::memory_order_release);
        } else {
            await_shutdown(runtime, thread_idx);
        }

        run_rc = run_status_.load(std::memory_order_acquire);
        if (args_dump_services_ != nullptr) args_dump_services_[thread_idx].stop();
        if (!broadcast_exit) {
            aicore_lifecycle_.signal_shutdown_partition(thread_idx);
            run_rc = join_retirement_barrier(runtime, shutdown_signaled_, aicpu_thread_num_, run_rc);
        }
        shutdown_rc = aicore_lifecycle_.finish_shutdown_partition(thread_idx, runtime);
        if (parallel_urma) {
            run_rc = join_retirement_barrier(runtime, retirement_arrived_, aicpu_thread_num_, run_rc);
        }
    }
    if (parallel_urma) {
        if (thread_idx == 0) parallel_urma_drained_ = true;
        urma_partition_reports_[thread_idx] = simpler::percounter::inspect_shutdown_urma_device_partition(
            *control, aicore_lifecycle_.cores_retired(), scheduler_timeout_cycles(), thread_idx, aicpu_thread_num_
        );
    }
    // Both outcomes reach the terminal record before this thread's arrival, and
    // with the state that produced each: folding shutdown_rc into run_rc first
    // would publish a teardown failure as an execution one. Every exit above
    // carries a code of its own today, so every arrival claims the audited
    // path — the claim is still counted rather than assumed, so a future exit
    // that reaches here without a code stops the run being publishable as Ok
    // instead of silently keeping it.
    terminal_.record_participant(run_rc, shutdown_rc);
    normal_path_claims_.fetch_add(1, std::memory_order_acq_rel);
    if (shutdown_rc != 0 && run_rc == 0) run_rc = shutdown_rc;
    completion_gate_.arrive_and_finalize_if_last(aicpu_thread_num_, [&] {
        // Every other participant's writes are visible here — the gate's
        // arrival is acq_rel and this is the thread that closed it — so this is
        // the one point where the run's final state can be read. Deciding the
        // record here and committing it after teardown is what keeps a teardown
        // fault from landing behind an already-published success.
        //
        // Two separate questions below, and this arrival answers neither. Did
        // every core stop — which is what licenses reading anything a core
        // wrote — and did the graph complete, which is what says how much data
        // the run owed. A partition that could not retire its cores returns
        // that failure and still arrives here.
        const bool cores_retired = aicore_lifecycle_.cores_retired();
        const int32_t header_status = snapshot_run_terminal(runtime, cores_retired);
        const int32_t graph_status = header_status != 0 ? header_status : run_status_.load(std::memory_order_acquire);
        const bool graph_completed = graph_status == 0 && args_dump_services_stopped();
        const bool diagnostics_settled = aicore_lifecycle_.settle_run_diagnostics(runtime, graph_completed);
        if (cores_retired) {
            AicoreWorkWindow work_window{};
            if (aicore_lifecycle_.retired_work_window(work_window, true)) {
                device_phase_set_aicore_work_window(work_window);
            }
            simpler::percounter::publish_calendar_task_timing(
                simpler::percounter::percounter_control(runtime), runtime->get_worker_count()
            );
        } else {
            // Device-owned trace cells, written by the cores. Reading them
            // while one of them may still be writing would publish this run's
            // timing from a half-written cell.
            LOG_ERROR(
                "%s", "A5 HBG AICore Scheduler: task timing is not published for a run whose cores did not prove "
                      "retirement"
            );
        }
        int32_t diagnostic_status = graph_status != 0 ? graph_status : terminal_.code();
        if (diagnostic_status == 0 && (!graph_completed || !diagnostics_settled)) diagnostic_status = -1;
        chip_swimlane_aicpu_note_execution_status(diagnostic_status);
    });
    return run_rc;
}

// The first failing lane publishes its immutable diagnostic before lane_error.
// A peer can still be waiting for that producer. Never read its live scratch.
static const kernel_validation::Failure *published_kernel_failure(Runtime *runtime, int32_t status) {
    if (status >= 0 || status < -PTO_RUNTIME_LATCHED_CODE_MAX || !is_kernel_error(-status)) return nullptr;
    auto *control = simpler::percounter::percounter_control(runtime);
    if (!control) return nullptr;
    cache_invalidate_range(&control->lane_error, sizeof(control->lane_error));
    if (__atomic_load_n(&control->lane_error, __ATOMIC_ACQUIRE) != static_cast<uint64_t>(-status)) return nullptr;
    const auto &failure = control->kernel_failure;
    cache_invalidate_range(&control->kernel_failure, sizeof(failure));
    return failure.code == -status ? &failure : nullptr;
}

int32_t AicpuExecutor::snapshot_run_terminal(Runtime *runtime, bool cores_retired) {
    // The shared header outranks a participant's own return: the supervisor
    // latches the AICore scheduler's error there, and a peer thread that only
    // waited on the shutdown barrier returns zero for the same run.
    //
    // A lane can report an error after publishing its final completion.
    // After the shutdown partitions arrive, one settle covers every lane.
    const int32_t header_status = settle_run_error(runtime);
    UrmaDrainState urma_state = UrmaDrainState::READY;
    if (parallel_urma_drained_) {
        if (auto *control = simpler::percounter::percounter_control(runtime);
            control != nullptr && control->urma.count != 0) {
            const auto report =
                simpler::percounter::merge_shutdown_urma_reports(urma_partition_reports_, aicpu_thread_num_);
            urma_state = simpler::percounter::publish_shutdown_urma_report(*control, report);
        }
    } else {
        urma_state = finish_urma_queues(runtime, cores_retired, true);
    }
    if (urma_state != UrmaDrainState::READY && header_status == 0 && !terminal_.has_failure())
        terminal_.record_participant(0, SIMPLER_NATIVE_RUN_URMA_DRAIN_FAILED);
    // The header is one cache line a core may still be writing when retirement
    // was not proved, so what it returns cannot make such a run Ok. It can
    // still make it worse: `run_terminal_select` reports a header or
    // participant error whatever the audited-path answer is, which is why the
    // read stays and only the verdict is withheld.
    const bool normal_path = cores_retired && normal_path_claims_.load(std::memory_order_acquire) == aicpu_thread_num_;
    const auto selection = run_terminal_select(normal_path, header_status, terminal_);
    const auto *failure = header_status == 0 ? nullptr : published_kernel_failure(runtime, header_status);
    terminal_publisher_.take(selection, failure, failure == nullptr ? 0 : sizeof(*failure));
    return header_status;
}

void AicpuExecutor::handoff_run_terminal() {
    if (!terminal_publisher_.handoff()) {
        // Nothing to publish is the normal shape for a run that never reached
        // its rendezvous; a refused record is a producer defect. Either way the
        // host reads the run as undecided, so say which one happened.
        LOG_INFO("%s", "aicpu_execute: no terminal record handed off for this run");
    }
}

void AicpuExecutor::reset_entry_state() {
    // Only invocation-private coordination is reset. The terminal publisher
    // and resource owners remain valid through teardown and publication.
    completion_gate_.reset_relaxed();
    terminal_.reset_relaxed();
    normal_path_claims_.store(0, std::memory_order_relaxed);
    shutdown_ready_.store(false, std::memory_order_relaxed);
    shutdown_signaled_.store(0, std::memory_order_relaxed);
    retirement_arrived_.store(0, std::memory_order_relaxed);
    graph_prepare_initialized_.store(false, std::memory_order_relaxed);
    parallel_urma_drained_ = false;
    run_status_.store(0, std::memory_order_relaxed);
    aicpu_thread_num_ = 0;
    init_failed_.store(false, std::memory_order_relaxed);
    hs_setup_done_.store(false, std::memory_order_relaxed);
    hs_config_done_.store(false, std::memory_order_relaxed);
    start_decision_.store(StartDecision::Pending, std::memory_order_relaxed);
    hs_arrived_.store(0, std::memory_order_relaxed);
    hs_release_arrived_.store(0, std::memory_order_relaxed);
    hs_thread_seq_.store(0, std::memory_order_relaxed);
    thread_idx_.store(0, std::memory_order_relaxed);
    init_failure_arrived_.store(0, std::memory_order_relaxed);
    reset_early_graph_state();
    init_done_.store(false, std::memory_order_release);
}

void AicpuExecutor::deinit(Runtime * /*runtime*/) {
    if (aicore_lifecycle_.cores_retired() && args_dump_services_stopped()) {
        delete[] args_dump_services_;
        args_dump_services_ = nullptr;
        args_dump_service_count_ = 0;
        args_dump_services_allocated_this_init_ = false;
    }
    aicore_lifecycle_.deinit();

    reset_entry_state();
}

// ===== Public Entry Point =====

extern "C" int32_t aicpu_prewarm_callable(Runtime *runtime) {
    // host_build_graph host-orch: the orchestration .so is dlopen'd on the HOST
    // during prepare_callable_impl and the whole task graph is built host-side,
    // so there is no device-side orchestrator .so to pre-load — prewarm is a
    // no-op. The symbol is retained because the platform onboard kernel
    // (src/a2a3/platform/onboard/aicpu/kernel.cpp) links it strongly via
    // simpler_aicpu_prewarm_callable; removing it would break the onboard link.
    (void)runtime;
    return 0;
}

/**
 * aicpu_execute - Main AICPU kernel execution entry point
 *
 * This is called by DynTileFwkBackendKernelServer in kernel.cpp.
 * Orchestrates the complete task runtime execution:
 * 1. Initialize executor: all threads enter init(), which handshakes the cores
 *    in parallel and barriers internally until init is complete (or a thread
 *    failed); its return value is authoritative on every thread.
 * 2. Execute tasks on managed cores
 * 3. Cleanup when last thread finishes
 *
 * @param runtime Pointer to Runtime structure
 * @return 0 on success, non-zero on error
 */
extern "C" int32_t aicpu_execute(Runtime *runtime) {
    if (runtime == nullptr) {
        LOG_ERROR("%s", "Invalid argument: null Runtime pointer");
        return -1;
    }
    LOG_INFO("%s", "aicpu_execute: Starting AICPU kernel execution");

    // init() barriers every thread internally until init is complete on the
    // leader (or a thread failed), then returns the status — so a non-zero
    // return is authoritative on all threads and no extra spin is needed.
    const int32_t init_rc = g_aicpu_executor.init(runtime);
    if (init_rc != 0) {
        LOG_ERROR("%s", "aicpu_execute: Initialization failed, aborting execution");
        const int32_t runtime_rc = runtime->dev.scheduler_bootstrap.packet_calendar_offset ?
                                       read_runtime_status(runtime) :
                                       g_aicpu_executor.settle_run_error(runtime);
        return runtime_rc != 0 ? runtime_rc : init_rc;
    }

    int32_t rc = g_aicpu_executor.run(runtime);
    if (rc != 0) {
        LOG_ERROR("aicpu_execute: Thread execution failed with rc=%d", rc);
    }

    int32_t runtime_rc = read_runtime_status(runtime);

    // The finalizer publishes cleanup eligibility only after runtime destruction.
    if (g_aicpu_executor.completion_gate_.claim_cleanup()) {
        LOG_DEBUG("aicpu_execute: All threads finished, cleaning up");
        g_aicpu_executor.deinit(runtime);
        g_aicpu_executor.handoff_run_terminal();
    }

    if (runtime_rc != 0) {
        LOG_ERROR("aicpu_execute: runtime failed with rc=%d", runtime_rc);
        return runtime_rc;
    }

    if (rc == 0) {
        LOG_DEBUG("%s", "aicpu_execute: Kernel execution completed successfully");
    }
    return rc;
}
