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
 * A5 calendar executor. Each lane runs its own ranges between the runtime's
 * READY/release and EXIT/acknowledgement handshakes.
 */

#pragma once

#include <type_traits>

#include "aicore/aicore.h"
#include "aicore/incore_state.h"
#include "aicore/pmu_collector_aicore.h"
#include "common/device_phase.h"
#include "common/platform_config.h"
#include "host_build_graph/tensor.h"
#include "async_completion_types.h"
#include "scheduler/async_completion.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"
#include "scheduler/scheduler_args_dump.h"
#include "scheduler/scheduler_args_dump_tensor.h"
#include "scheduler/scheduler_graph.h"
#include "scheduler/gm.h"
#include "scheduler/lane_error.h"
#include "scheduler/image_read.h"
#include "scheduler/ssbuf.h"
#include "scheduler/soc_sram.h"
#include "scheduler/scheduler_topology.h"
#include "scheduler/scheduler_watchdog.h"
#include "aicore/aicore_profiling_state.h"
#include "profiling.h"
#include "aicore/chip_swimlane_collector_aicore.h"

namespace simpler::percounter {
namespace {

typedef void (*PercounterKernelFunc)(__gm__ int64_t *);

// The lifecycle word is shared by all lanes, including ones idle for the entire graph.
inline constexpr uint64_t PERCOUNTER_EXIT_POLL_CYCLES = 16 * (PLATFORM_PROF_SYS_CNT_FREQ / 1000000);  // 16 us

struct PercounterKernelTimes {
    uint64_t dispatch, start, kernel_end;
};

struct PercounterL2Handoff {
    uint64_t prefetch_begin, prefetch_end;
    // Slots hold the current completion signal and the successor's entry signal.
    // A set low bit in the start timestamp marks the cube's MIX wait-and-relay path.
    uint64_t signal_begin[2], signal_end[2];
    uint64_t row_binding_begin, row_binding_end;
    uint64_t next_entry, binding_begin, binding_end;
    uint64_t wait_begin, wait_end;
    // The low three bits identify the peer lanes polled by the MIX leader.
    uint64_t mix_arrival_begin_and_mask, mix_arrival_end;

    inline __aicore__ void clear() {
        prefetch_begin = 0;
        signal_begin[0] = signal_begin[1] = 0;
        row_binding_begin = 0;
        binding_begin = 0;
        wait_begin = 0;
        mix_arrival_begin_and_mask = 0;
    }
};

// Pending diagnostic rows are lane-private until the calendar returns. Use at most 1 KiB
// of the L2 executor's scalar stack and spill longer streams to the per-worker GM partition.
struct PercounterL2Row {
    PercounterKernelTimes times;
    uint64_t completion, extra_address, row_begin;
    PercounterWaitObservation wait;
    uint32_t block_shape, range_index;
    PercounterL2Handoff handoff;
};
static_assert(alignof(PercounterL2Row) == alignof(uint64_t));
inline constexpr uint32_t PERCOUNTER_L2_STAGED_ROWS = 1024 / sizeof(PercounterL2Row);
static_assert(PERCOUNTER_L2_STAGED_ROWS > 0);

struct LaneConfig {
    mutable bool defer_enabled{true};
    __gm__ ChipSwimlaneActiveHead *profile_head{nullptr};
    ChipSwimlaneAicoreLocalState *profile{nullptr};
    PercounterScalarTrace *scalar{nullptr};
    __gm__ PercounterProfileBuffer *profile_buffer{nullptr};
    __gm__ void *task_records{nullptr};
    uint32_t task_capacity{0};
    uint32_t *profile_task_count{nullptr};
    uint32_t *task_dropped{nullptr};
    __gm__ PercounterTaskEvent *task_events{nullptr};
    uint32_t task_event_capacity{0};
    mutable uint32_t task_event_count{0};
    mutable uint32_t task_event_dropped{0};
    mutable PercounterTaskTiming pending_task{};
    mutable bool pending_task_valid{false};
    mutable PercounterWaitObservation *active_wait{nullptr};
    PercounterL2Row *l2_rows{nullptr};
    mutable AicoreWorkWindow work_window{};
    __gm__ TaskTimingRecord *task_timing_slots{nullptr};
    mutable __gm__ ChipSwimlaneAicoreTaskRecord *pending_stream_record{nullptr};
    uint32_t barrier_count{0};
    __gm__ volatile uint32_t *lifecycle_notify;
    __gm__ PercounterControl *control;
    bool args_dump_enabled{false};
    uint64_t pmu_reg_base{0};
    __gm__ PercounterCounter *counters;
    uint64_t task_count;
    __gm__ pto2::resident::AsyncGroupData *async_group;
    __gm__ DeferredCompletionEntry *async_entries;
    __gm__ PercounterAsyncCompletion *async_completions;
    uint64_t async_completion_capacity;
    int32_t cluster_index;
    int32_t cluster_lane;
    uint32_t cluster_count;
    uint32_t aiv_per_cluster;
    uint32_t urma_sender_plus_one;
    PERCOUNTER_SSBUF PercounterSsbufRegion *ssbuf;
    PERCOUNTER_SSBUF PercounterInvocationContext *lane_context;

    inline __aicore__ void bind_ssbuf(PERCOUNTER_SSBUF PercounterSsbufRegion *region) {
        ssbuf = region;
        lane_context = &region->contexts[cluster_lane].value;
    }
};

inline __aicore__ void percounter_publish_stream_records(ChipSwimlaneAicoreLocalState *profile) {
    auto *records = reinterpret_cast<__gm__ uint8_t *>(profile->cached_buf->records);
    const uint64_t bytes = uint64_t{profile->slot_within_buf} * sizeof(ChipSwimlaneAicoreTaskRecord);
    for (uint64_t offset = 0; offset < bytes; offset += 64)
        dcci(records + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);
    chip_swimlane_aicore_publish_task_count(profile);
}

inline __aicore__ void percounter_flush_stream_records(ChipSwimlaneAicoreLocalState *profile) {
    if (profile->cached_buf != nullptr && profile->slot_within_buf > 0 &&
        profile->slot_within_buf < PLATFORM_AICORE_BUFFER_SIZE)
        percounter_publish_stream_records(profile);
}

inline __aicore__ uint64_t percounter_l2_clock() {
    if constexpr (TaskProfileCompilation<>::enabled) return get_sys_cnt_aicore();
    return 0;
}

inline __aicore__ void
percounter_confirm_l2_wait(const LaneConfig &cfg, uint64_t begin, PercounterWaitSource source, uint32_t rounds = 0) {
    if constexpr (TaskProfileCompilation<>::enabled) {
        const uint64_t ready = get_sys_cnt_aicore();
        // A row can acquire a hardware barrier and then check one or more input counters.
        if (cfg.active_wait->detail == 0) {
            cfg.active_wait->begin = begin;
        } else if (source == PercounterWaitSource::WaitCalendarBarrier ||
                   source == PercounterWaitSource::AdvanceCalendarBarrier) {
            // This interval includes an earlier check and cannot be assigned to one barrier call.
            source = PercounterWaitSource::HardwareBarrier;
        }
        cfg.active_wait->ready = ready;
        cfg.active_wait->detail = static_cast<uint32_t>(source) |
                                  (rounds < (1U << (32 - WAIT_ROUNDS_SHIFT)) ? rounds << WAIT_ROUNDS_SHIFT : 0);
    }
}

template <typename Dst, typename Src>
inline __aicore__ void percounter_copy_wait(Dst &dst, const Src &src) {
    dst.detail = src.detail;
    dst.begin = src.detail == 0 ? 0 : src.begin;
    dst.ready = src.detail == 0 ? 0 : src.ready;
}
template <typename Times, typename Wait>
inline __aicore__ void percounter_expand_l2_row(
    __gm__ PercounterL2TaskTiming &dst, const Times &times, uint64_t entry, const __gm__ CalendarExecutionExtra &extra,
    uint64_t completion, const Wait &wait, uint32_t range_index, uint64_t row_begin
) {
    percounter_copy_wait(dst.wait, wait);
    dst.timing.dispatch = times.dispatch;
    dst.timing.start = times.start;
    dst.timing.kernel_end = times.kernel_end;
    dst.timing.l2_range_index = range_index;
    dst.l2_row_begin = row_begin;
    dst.timing.entry = entry;
    dst.completion_event = completion;
    const auto token = extra.shell_task_id < 0 ? TaskId::make_global(percounter_order_task_id(entry)) :
                                                 TaskId::make_sub_task(extra.shell_task_id, extra.local_task_id);
    TaskId::assign(dst.timing.task_token, token);
}

inline __aicore__ void percounter_append_l2_row(
    const LaneConfig &cfg, PercounterL2Row *staged, const PercounterKernelTimes &times, uint64_t entry,
    const __gm__ CalendarExecutionExtra *extra, uint64_t completion, uint32_t range_index, uint64_t row_begin
) {
    if (staged != nullptr) {
        ++*cfg.profile_task_count;
        staged->times = times;
        staged->completion = completion;
        staged->extra_address = reinterpret_cast<uint64_t>(extra);
        staged->block_shape = static_cast<uint32_t>(entry >> PERCOUNTER_ORDER_BLOCK_IDX_SHIFT);
        staged->range_index = range_index;
        staged->row_begin = row_begin;
        return;
    }
    const uint32_t index = *cfg.profile_task_count;
    if (index >= cfg.task_capacity) {
        if (*cfg.task_dropped != UINT32_MAX) ++*cfg.task_dropped;
        return;
    }
    ++*cfg.profile_task_count;
    percounter_expand_l2_row(
        static_cast<__gm__ PercounterL2TaskTiming *>(cfg.task_records)[index], times, entry, *extra, completion,
        *cfg.active_wait, range_index, row_begin
    );
}

inline __aicore__ void percounter_commit_task_timing(const LaneConfig &cfg) {
    if (!cfg.pending_task_valid) return;
    if (cfg.profile_buffer != nullptr) {
        const uint32_t index = *cfg.profile_task_count;
        if (index < cfg.task_capacity) {
            auto *record = static_cast<__gm__ PercounterTaskTiming *>(cfg.task_records) + index;
            record->dispatch = cfg.pending_task.dispatch;
            record->start = cfg.pending_task.start;
            record->finish = cfg.pending_task.finish;
            TaskId::assign(record->task_token, cfg.pending_task.task_token);
            if constexpr (task_profile_compiled) {
                record->entry = cfg.pending_task.entry;
                record->kernel_end = cfg.pending_task.kernel_end;
            }
            ++*cfg.profile_task_count;
        } else if (*cfg.task_dropped != UINT32_MAX) ++*cfg.task_dropped;
    } else {
        auto *record = cfg.pending_stream_record;
        record->start_time = cfg.pending_task.start;
        record->end_time = cfg.pending_task.kernel_end;
        TaskId::assign(record->task_token, cfg.pending_task.task_token);
        record->reg_task_id = cfg.profile->cached_buf_seq * PLATFORM_AICORE_BUFFER_SIZE + cfg.profile->slot_within_buf;
        record->percounter_block_shape =
            static_cast<uint32_t>(cfg.pending_task.entry >> PERCOUNTER_ORDER_BLOCK_IDX_SHIFT);
        if (cfg.profile->slot_within_buf == PLATFORM_AICORE_BUFFER_SIZE) percounter_publish_stream_records(cfg.profile);
    }
    cfg.pending_task_valid = false;
}

inline __aicore__ uint64_t percounter_task_event_clock(const LaneConfig &cfg) {
    if constexpr (TaskProfileCompilation<>::enabled) return get_sys_cnt_aicore();
    if constexpr (task_profile_compiled) {
        if (cfg.task_events != nullptr) return get_sys_cnt_aicore();
    }
    return 0;
}

inline __aicore__ uint64_t percounter_detail_event_clock(const LaneConfig &cfg) {
    if constexpr (profile_compiled) return percounter_task_event_clock(cfg);
    return 0;
}

inline __aicore__ __gm__ PercounterTaskEvent *percounter_record_task_event(
    const LaneConfig &cfg, PercounterTaskEventKind kind, uint64_t entry, uint64_t cycles, uint64_t detail = 0
) {
    if constexpr (task_profile_compiled) {
        if (cycles == 0) return nullptr;
        if (cfg.task_event_count == cfg.task_event_capacity) {
            if (cfg.task_event_dropped != UINT32_MAX) ++cfg.task_event_dropped;
            return nullptr;
        }
        auto *record = &cfg.task_events[cfg.task_event_count++];
        record->cycles = cycles;
        record->entry = entry;
        record->detail = detail;
        record->kind = kind;
        return record;
    }
    return nullptr;
}

inline __aicore__ void
percounter_flush_l2_handoff(const LaneConfig &cfg, const PercounterL2Handoff &h, uint64_t entry) {
    using Kind = PercounterTaskEventKind;
    if (h.prefetch_begin)
        percounter_record_task_event(cfg, Kind::HandoffPrefetchBinding, entry, h.prefetch_begin, h.prefetch_end);
    for (uint32_t i = 0; i < 2; ++i) {
        if (h.signal_begin[i])
            percounter_record_task_event(
                cfg, (h.signal_begin[i] & 1) ? Kind::HandoffRelayBarrier : Kind::HandoffSignalBarrier, entry,
                h.signal_begin[i] >> 1, h.signal_end[i]
            );
    }
    if (h.row_binding_begin)
        percounter_record_task_event(cfg, Kind::HandoffLoadBinding, entry, h.row_binding_begin, h.row_binding_end);
    if (h.binding_begin)
        percounter_record_task_event(cfg, Kind::HandoffLoadBinding, h.next_entry, h.binding_begin, h.binding_end);
    if (h.wait_begin) percounter_record_task_event(cfg, Kind::HandoffWaitBarrier, entry, h.wait_begin, h.wait_end);
    if (h.mix_arrival_begin_and_mask) {
        if (auto *event = percounter_record_task_event(
                cfg, Kind::HandoffMixArrival, entry, h.mix_arrival_begin_and_mask >> 3, h.mix_arrival_end
            ))
            event->wait_detail = h.mix_arrival_begin_and_mask & 7U;
    }
}

inline __aicore__ void
percounter_fail(const LaneConfig &cfg, SchedulerGraphResult result, int64_t task_id = -1, uint64_t detail = 0) {
    percounter_publish_lane_error(cfg.control, result, task_id, detail);
}

inline __aicore__ bool percounter_exit_signalled(const LaneConfig &cfg, uint64_t &last_poll) {
    const uint64_t now = get_sys_cnt_aicore();
    if (now - last_poll < PERCOUNTER_EXIT_POLL_CYCLES) return false;
    last_poll = now;
    return (percounter_soc_sram_read(*cfg.lifecycle_notify) & AICORE_LIFECYCLE_EXIT_BIT) != 0;
}

inline __aicore__ __gm__ pto2::resident::AsyncGroupData *percounter_init_async_record(
    __gm__ PercounterControl *control, int block_idx, uint64_t group_offset, uint64_t entries_offset,
    uint64_t run_epoch, uint32_t cluster_count
) {
    using pto2::resident::AsyncGroupData;
    const uint64_t lane = static_cast<uint64_t>(block_idx);
    auto *record = scheduler_state_at<AsyncGroupData>(control, group_offset);
    record->run_epoch = run_epoch;
    record->task_ref = 0;
    record->group_index = static_cast<uint32_t>(lane);
    record->block_index = 0;
    record->subtask_slot = 0;
    record->capacity = PERCOUNTER_ASYNC_CAPACITY;
    record->entries_bytes = PERCOUNTER_ASYNC_CAPACITY * sizeof(DeferredCompletionEntry);
    record->count = 0;
    record->error_code = SIMPLER_ERROR_NONE;
    record->reservation_serial = 0;
    record->reservation_limit = 0;
    record->reservation_begin = 0;
    record->reservation_written = 0;
    record->state = pto2::resident::AsyncPublicationState::OPEN;
    record->sdma_guards_offset = control->sdma_guards_offset;
    record->sdma_guard_count = cluster_count;
    record->entries_offset = entries_offset;
    for (uint64_t offset = 0; offset < sizeof(AsyncGroupData); offset += 64)
        dcci(reinterpret_cast<__gm__ uint8_t *>(record) + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);
    return record;
}

struct CalendarKernelCall {
    PercounterKernelFunc kernel;
    __gm__ int64_t *arguments;
    __gm__ TaskTimingRecord *timing_slot;
};

// Host uploads the per-worker partitions before discovery. Capture their immutable
// addresses and bounds here; topology and the physical identity still come from the lane.
struct PercounterL2Binding {
    __gm__ PercounterProfileBuffer *header;
    __gm__ PercounterL2TaskTiming *tasks;
    __gm__ PercounterTaskEvent *events;
    uint32_t task_capacity;
    uint32_t event_capacity;
};

inline __aicore__ PercounterL2Binding percounter_prepare_l2_binding(__gm__ PercounterControl *control, int worker) {
    auto *profiling = reinterpret_cast<__gm__ uint8_t *>(control->profiling_address);
    auto *header = scheduler_state_at<PercounterProfileBuffer>(profiling, control->profile_buffers_offset) + worker;
    return {
        header, scheduler_state_at<PercounterL2TaskTiming>(profiling, header->task_records_offset),
        scheduler_state_at<PercounterTaskEvent>(profiling, header->event_records_offset), header->task_capacity,
        header->event_capacity
    };
}

inline __aicore__ void percounter_publish_profile_identity(
    __gm__ PercounterProfileBuffer *header, int worker, CoreType type, SchedulerClusterCoordinate coordinate
) {
    header->worker_id = worker;
    header->physical_core_id = get_physical_core_id();
    header->core_type = static_cast<int32_t>(type);
    header->cluster_index = coordinate.cluster_index;
    header->cluster_lane = coordinate.cluster_lane;
}

struct PercounterLaneBinding {
    __gm__ pto2::resident::AsyncGroupData *group;
    uint64_t group_offset;
    uint64_t entries_offset;
    uint64_t run_epoch;
    __gm__ TaskTimingRecord *task_timing_slots;
    __gm__ PercounterCounter *counters;
    __gm__ PercounterAsyncCompletion *async_completions;
    uint64_t async_completion_capacity;
    uint64_t task_count;
    uint64_t image_bytes;
    uint64_t calendar_offset;
    uint64_t profiling_level;
    bool valid_task_count;
    bool args_dump_enabled;
};

inline __aicore__ PercounterLaneBinding
percounter_prepare_lane_binding(__gm__ PercounterControl *control, int block_idx, uint32_t cluster_count) {
    const uint64_t worker = static_cast<uint64_t>(block_idx);
    const uint64_t group_offset = control->async_groups_offset + worker * sizeof(pto2::resident::AsyncGroupData);
    const uint64_t entries_offset =
        control->async_entries_offset + worker * PERCOUNTER_ASYNC_CAPACITY * sizeof(DeferredCompletionEntry);
    const uint64_t run_epoch = control->async_run_epoch;
    // The host owns these fields. AICPU publishes topology and endpoints at START.
    PercounterLaneBinding binding{};
    binding.group =
        percounter_init_async_record(control, block_idx, group_offset, entries_offset, run_epoch, cluster_count);
    binding.group_offset = group_offset;
    binding.entries_offset = entries_offset;
    binding.run_epoch = run_epoch;
    const uint64_t timing_offset = control->task_timing_offset;
    if (timing_offset != 0)
        binding.task_timing_slots =
            scheduler_state_at<TaskTimingRecord>(control, timing_offset) + block_idx * NUM_TASK_TIMING_SLOTS;
    binding.counters = scheduler_state_at<PercounterCounter>(control, control->counters_offset);
    binding.async_completions =
        scheduler_state_at<PercounterAsyncCompletion>(control, control->async_completions_offset);
    binding.async_completion_capacity = control->async_completion_capacity;
    binding.task_count = control->task_count;
    binding.image_bytes = control->image_bytes;
    binding.calendar_offset = control->calendar_offset;
    binding.profiling_level = control->profiling_level;
    binding.valid_task_count = control->table_task_count == control->graph_storage_count;
    binding.args_dump_enabled = control->args_dump_offset != 0;
    return binding;
}

#if defined(__CCE_AICORE__) && __NPU_ARCH__ == 3510
inline __aicore__ void percounter_preload_calendar_entry(uint64_t function) {
    constexpr uint64_t instruction_window = 2048;
    const auto *code = reinterpret_cast<const void *>(function & ~(instruction_window - 1));
    __cce_scalar::preload(code, 1);
}
#endif

#if defined(__CCE_AICORE__)
inline __aicore__ void percounter_prefetch_arguments(__gm__ DispatchPayload *payload, uint64_t prefetch_word) {
    const auto prefetch = calendar_decode_argument_prefetch(prefetch_word);
#pragma clang loop unroll_count(4)
    for (uint32_t offset = 0; offset < prefetch.argument_bytes; offset += CALENDAR_PREFETCH_LINE_BYTES)
        dc_preload(payload->args, offset);

    auto *tensors =
        reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(payload->args) - prefetch.tensor_distance);
#pragma clang loop unroll_count(4)
    for (uint32_t offset = 0; offset < prefetch.tensor_bytes; offset += sizeof(simpler::hbg::Tensor))
        dc_preload(tensors, offset);
}

inline __aicore__ bool percounter_prefetch_calendar_arguments(const __gm__ volatile CalendarDispatch &dispatch) {
    auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(dispatch.args_address);
    if (payload == nullptr) return false;
    percounter_prefetch_arguments(payload, dispatch.prefetch_word);
    return true;
}
#endif

inline __aicore__ void percounter_clear_mix_signal() {
    auto &signal = percounter_ssbuf_region(platform_ssbuf_hardware_base_address())->mix;
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
        percounter_ssbuf_store_field(&signal.arrive[lane], uint32_t{0});
        percounter_ssbuf_store_field(&signal.release[lane], uint32_t{0});
    }
    percounter_memory_barrier();
}

#include "calendar_args_dump.h"
#include "calendar_loop.h"

inline __aicore__ const __gm__ CalendarRangeHeader *
percounter_lane_calendar(__gm__ PercounterControl *control, const PercounterLaneBinding &binding) {
    const uint64_t offset = binding.calendar_offset;
    if (offset < sizeof(PercounterControl) || offset % alignof(CalendarRangeHeader) != 0 ||
        offset > binding.image_bytes || sizeof(CalendarRangeHeader) > binding.image_bytes - offset)
        return nullptr;
    return scheduler_state_at<CalendarRangeHeader>(control, offset);
}

inline __aicore__ void percounter_bind_lane_barriers(
    LaneConfig &cfg, __gm__ PercounterControl *control, const PercounterLaneBinding &binding
) {
    const auto *calendar = percounter_lane_calendar(control, binding);
    if (calendar == nullptr || calendar->barrier_count == 0) return;
    const auto *barriers = percounter_calendar_table<CalendarBarrierKind>(
        reinterpret_cast<const __gm__ uint8_t *>(calendar), binding.image_bytes - binding.calendar_offset,
        calendar->barrier_kinds_offset, calendar->barrier_count
    );
    if (barriers != nullptr) cfg.barrier_count = calendar->barrier_count;
}

template <bool Empty = false>
inline __aicore__ AicoreWorkWindow run_percounter_lane(
    __gm__ PercounterControl *control, int block_idx, CoreType core_type, __gm__ volatile uint32_t *lifecycle_notify,
    const PercounterLaneBinding &binding, const PercounterL2Binding *l2_binding = nullptr
) {
    // The caller invalidates the data cache after observing AICPU READY.
    // Configuration is immutable after that publication; use cached loads here.
    // Progress, dependency and exit words retain their bypass/atomic accesses.
    const bool is_aic = core_type == CoreType::AIC;
    SchedulerClusterCoordinate coordinate{-1, -1};
    const uint64_t cluster_count = control->cluster_count;
    const uint64_t aiv_per_cluster = control->aiv_per_cluster;
    if (!scheduler_cluster_coordinate_from_worker(
            block_idx, is_aic, static_cast<int32_t>(cluster_count), static_cast<int32_t>(aiv_per_cluster), &coordinate
        )) {
        // A lane outside the topology the AICPU published has no payload slot.
        percounter_gm_compare_exchange(
            control->lane_error, uint64_t{0}, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS)
        );
        return {};
    }

    if constexpr (Empty) return {};

    LaneConfig cfg{};
    percounter_bind_lane_barriers(cfg, control, binding);
    // The other executor variants never take this address or initialize the array.
    PercounterL2Row local_rows[TaskProfileCompilation<>::enabled ? PERCOUNTER_L2_STAGED_ROWS : 1];
    if constexpr (TaskProfileCompilation<>::enabled) cfg.l2_rows = local_rows;
    cfg.lifecycle_notify = lifecycle_notify;
    PercounterScalarTrace scalar{};
    PercounterScalarBinding scalar_binding;
    uint32_t task_count = 0;
    uint32_t task_dropped = 0;
    const uint64_t level = binding.profiling_level;
    if (level >= 2) {
        auto *profiling = reinterpret_cast<__gm__ uint8_t *>(control->profiling_address);
        if constexpr (TaskProfileCompilation<>::enabled) {
            cfg.profile_buffer = l2_binding->header;
            cfg.task_records = l2_binding->tasks;
            cfg.task_capacity = l2_binding->task_capacity;
            cfg.task_events = l2_binding->events;
            cfg.task_event_capacity = l2_binding->event_capacity;
        } else {
            cfg.profile_buffer =
                scheduler_state_at<PercounterProfileBuffer>(profiling, control->profile_buffers_offset) + block_idx;
            cfg.task_records =
                scheduler_state_at<PercounterTaskTiming>(profiling, cfg.profile_buffer->task_records_offset);
            cfg.task_capacity = cfg.profile_buffer->task_capacity;
            percounter_publish_profile_identity(cfg.profile_buffer, block_idx, core_type, coordinate);
            if constexpr (profile_compiled) {
                cfg.task_events =
                    scheduler_state_at<PercounterTaskEvent>(profiling, cfg.profile_buffer->event_records_offset);
                cfg.task_event_capacity = cfg.profile_buffer->event_capacity;
            }
        }
        cfg.profile_task_count = &task_count;
        cfg.task_dropped = &task_dropped;
        if constexpr (profile_compiled) {
            scalar.buffer = cfg.profile_buffer;
            scalar.records = scheduler_state_at<uint64_t>(profiling, scalar.buffer->scalar_records_offset);
            scalar.window_start = percounter_scalar_clock();
            scalar.function_min_cycles = level >= 4 ? 0 : PLATFORM_PROF_SYS_CNT_FREQ / 1000000;
            cfg.scalar = &scalar;
            if (level >= 4) scalar_binding.attach(&scalar);
        }
    }
    ProfileScope setup_scope(cfg.scalar, ProfilePhase::LaneSetup);
    cfg.control = control;
    cfg.task_timing_slots = binding.task_timing_slots;
    cfg.counters = binding.counters;
    cfg.task_count = binding.task_count;
    if (!binding.valid_task_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_TASK_COUNT);
        return {};
    }
    cfg.async_group = binding.group;
    cfg.async_entries = scheduler_state_at<DeferredCompletionEntry>(control, binding.entries_offset);
    cfg.async_completions = binding.async_completions;
    cfg.async_completion_capacity = binding.async_completion_capacity;
    cfg.cluster_index = coordinate.cluster_index;
    cfg.cluster_lane = coordinate.cluster_lane;
    cfg.cluster_count = static_cast<uint32_t>(cluster_count);
    cfg.aiv_per_cluster = static_cast<uint32_t>(aiv_per_cluster);
    if (control->urma.count != 0 && !is_aic) {
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
        cfg.urma_sender_plus_one = static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid()) + 1;
#else
        cfg.urma_sender_plus_one = cfg.cluster_index * cfg.aiv_per_cluster + cfg.cluster_lane;
#endif
    }

    // Lane setup precedes the first calendar range.
    dsb((mem_dsb_t)0);
    cfg.bind_ssbuf(percounter_ssbuf_region(platform_ssbuf_hardware_base_address()));
    auto *context = cfg.lane_context;
    context->global.sub_block_id = cfg.cluster_lane == 2 ? 1 : 0;
    context->global.async_present = 1;
    context->global.async_image_address = reinterpret_cast<uint64_t>(control);
    context->global.async_image_bytes = binding.image_bytes;
    context->global.async_run_epoch = binding.run_epoch;
    context->global.async_group_offset = binding.group_offset;
    context->global.async_group_index = static_cast<uint32_t>(block_idx);
    context->global.async_output_capture_refused = 0;
    percounter_ssbuf_store_field(&context->async_touched, uint32_t{0});
#if defined(__CPU_SIM)
    if (!percounter_bind_sim_context(context)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return {};
    }
#endif
    ChipSwimlaneAicoreLocalState profile{};
    const uint32_t dfx_flags = get_aicore_profiling_flag();
    if (level == 1 && SIMPLER_GET_DFX_FLAG(dfx_flags, SIMPLER_DFX_FLAG_CHIP_SWIMLANE)) {
        cfg.profile_head = get_chip_swimlane_aicore_head();
        if (cfg.profile_head != nullptr) cfg.profile = &profile;
    }
    setup_scope.close();
    cfg.args_dump_enabled = binding.args_dump_enabled;
    if (SIMPLER_GET_DFX_FLAG(dfx_flags, SIMPLER_DFX_FLAG_PMU)) cfg.pmu_reg_base = get_aicore_pmu_reg_base();
    percounter_calendar_loop(cfg, binding.calendar_offset, binding.image_bytes);
    percounter_commit_task_timing(cfg);
    if (cfg.profile != nullptr) percounter_flush_stream_records(&profile);
    if (cfg.task_timing_slots != nullptr) {
        auto *slots = reinterpret_cast<__gm__ uint8_t *>(cfg.task_timing_slots);
        for (uint64_t offset = 0; offset < NUM_TASK_TIMING_SLOTS * sizeof(TaskTimingRecord); offset += 64)
            dcci(slots + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dsb((mem_dsb_t)0);
    }
    if (cfg.profile_buffer != nullptr) {
        if constexpr (TaskProfileCompilation<>::enabled) {
            percounter_publish_profile_identity(cfg.profile_buffer, block_idx, core_type, coordinate);
            const uint32_t staged = task_count < PERCOUNTER_L2_STAGED_ROWS ? task_count : PERCOUNTER_L2_STAGED_ROWS;
            for (uint32_t i = 0; i < staged; ++i) {
                const auto &src = cfg.l2_rows[i];
                const auto &extra = *reinterpret_cast<const __gm__ CalendarExecutionExtra *>(src.extra_address);
                const uint64_t entry = (uint64_t{src.block_shape} << PERCOUNTER_ORDER_BLOCK_IDX_SHIFT) | extra.task_id;
                percounter_flush_l2_handoff(cfg, src.handoff, entry);
                percounter_expand_l2_row(
                    static_cast<__gm__ PercounterL2TaskTiming *>(cfg.task_records)[i], src.times, entry, extra,
                    src.completion, src.wait, src.range_index, src.row_begin
                );
            }
        }
        cfg.profile_buffer->task_committed = task_count;
        cfg.profile_buffer->task_dropped = task_dropped;
        auto *records = reinterpret_cast<__gm__ uint8_t *>(cfg.task_records);
        constexpr auto record_bytes =
            TaskProfileCompilation<>::enabled ? sizeof(PercounterL2TaskTiming) : sizeof(PercounterTaskTiming);
        for (uint64_t offset = 0; offset < uint64_t{task_count} * record_bytes; offset += 64)
            dcci(records + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
        if constexpr (task_profile_compiled) {
            cfg.profile_buffer->event_committed = cfg.task_event_count;
            cfg.profile_buffer->event_dropped = cfg.task_event_dropped;
            auto *events = reinterpret_cast<__gm__ uint8_t *>(cfg.task_events);
            for (uint64_t offset = 0; offset < uint64_t{cfg.task_event_count} * sizeof(PercounterTaskEvent);
                 offset += 64)
                dcci(events + offset, SINGLE_CACHE_LINE, CACHELINE_OUT);
        }
        if constexpr (profile_compiled) scalar.finish(percounter_scalar_clock(), level >= 4);
        dcci(cfg.profile_buffer, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dcci(reinterpret_cast<__gm__ uint8_t *>(cfg.profile_buffer) + 64, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dsb((mem_dsb_t)0);
    }
    return cfg.work_window;
}

// Only a worker rejected by this launch may leave without a register handshake.
// The request is an odd EXIT generation. Clearing it acknowledges the request;
// retirement still fails because this worker has no verified physical window.
inline __aicore__ bool percounter_ack_rejected_exit(__gm__ uint32_t &request, uint32_t signal) {
    if ((signal & AICORE_LIFECYCLE_EXIT_BIT) == 0) return false;
    percounter_memory_barrier();  // Order the SoC SRAM observation before reading the published GM request.
    if (percounter_gm_read(request) != signal) return false;
    percounter_gm_store(request, uint32_t{0});
    percounter_memory_barrier();
    return true;
}

enum class PercounterAdmission { Start, Retire, Rejected };

inline __aicore__ PercounterAdmission percounter_wait_for_admission(
    __gm__ PercounterControl *control, int block_idx, __gm__ uint32_t *request, __gm__ volatile uint32_t &lifecycle,
    uint32_t previous
) {
    // A worker that first samples the already-published EXIT has no later
    // transition to wait for. The launch-cleared slot disambiguates a retained EXIT.
    if (request != nullptr && percounter_ack_rejected_exit(*request, previous)) return PercounterAdmission::Rejected;
    // The timeout is bypass-loaded. START acquires the remaining launch image.
    const uint64_t timeout_cycles = control != nullptr ? percounter_gm_read(control->scheduler_timeout_cycles) : 0;
    const uint64_t ready_wait_start = get_sys_cnt_aicore();
    const uint64_t poll_cycles = 512U + 16U * static_cast<uint32_t>(block_idx);
    bool timed_out = false;
    for (;;) {
        const uint32_t signal = percounter_soc_sram_read(lifecycle);
        if (signal != previous) {
            if (signal & AICORE_LIFECYCLE_EXIT_BIT)
                return request != nullptr && percounter_ack_rejected_exit(*request, signal) ?
                           PercounterAdmission::Rejected :
                           PercounterAdmission::Retire;
            if (control != nullptr && !timed_out) return PercounterAdmission::Start;
        }
        if (control != nullptr && !timed_out &&
            scheduler_watchdog_expired(ready_wait_start, get_sys_cnt_aicore(), timeout_cycles)) {
            percounter_gm_compare_exchange(
                control->lane_error, uint64_t{0}, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT)
            );
            timed_out = true;
        }
        const uint64_t poll_start = get_sys_cnt_aicore();
        while (get_sys_cnt_aicore() - poll_start < poll_cycles)
            SPIN_WAIT_HINT();
    }
}

/**
 * A percounter AICore, from its report to the COND nonce acknowledgement.
 *
 * The lane samples the lifecycle generation before reporting, waits for START,
 * executes its ranges and acknowledges the AICPU's EXIT.
 */
template <bool Empty = false>
inline __aicore__ void percounter_aicore_execute(__gm__ Runtime *runtime, int block_idx, CoreType core_type) {
    __gm__ Handshake *handshake =
        (__gm__ Handshake *)(&reinterpret_cast<__gm__ RuntimeSharedState *>(runtime->dev.shared_state_addr)
                                  ->workers[block_idx]);
    __gm__ PercounterControl *control =
        reinterpret_cast<__gm__ PercounterControl *>(runtime->dev.scheduler_bootstrap.worker_context_base);
    percounter_observe_cache_line(handshake);

    auto *lifecycle =
        reinterpret_cast<__gm__ volatile uint32_t *>(runtime->dev.scheduler_bootstrap.lifecycle_notify_address);
    // The Host rejects an incomplete lease before launch. A malformed
    // bootstrap cannot publish a report for a gate this lane cannot observe.
    if (lifecycle == nullptr) return;
    const uint32_t previous = percounter_soc_sram_read(*lifecycle);
    percounter_memory_barrier();  // Complete the sample before discovery can authorize START or EXIT.

    const bool valid_control =
        control != nullptr && reinterpret_cast<uint64_t>(control) % alignof(PercounterControl) == 0;
#if defined(__CCE_AICORE__)
    // A preceding invocation may have left the physical core in atomic store mode.
    set_atomic_none();
#endif
    PercounterLaneBinding binding{};
    PercounterL2Binding l2_binding{};
    if (valid_control) {
        const int32_t clusters = runtime->dev.worker_count / PLATFORM_CORES_PER_BLOCKDIM;
        percounter_observe_data_cache(reinterpret_cast<__gm__ void *>(control));
        binding = percounter_prepare_lane_binding(control, block_idx, static_cast<uint32_t>(clusters));
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (binding.profiling_level == 2) l2_binding = percounter_prepare_l2_binding(control, block_idx);
        }
        const int32_t vector_rank = block_idx - clusters;
        // START follows discovery of every lane. The V0 report includes the
        // completion of this cluster's SSBUF initialization.
        if (core_type == CoreType::AIV && vector_rank >= 0 && vector_rank % PLATFORM_AIV_CORES_PER_BLOCKDIM == 0 &&
            percounter_gm_read(control->requires_mix_init) != 0)
            percounter_clear_mix_signal();
    }

    const uint64_t report_epoch = get_aicore_report_epoch();
    handshake->work_start_cycle = 0;
    handshake->work_end_cycle = 0;
    if (report_epoch != 0) {
        aicore_stage_native_report(
            handshake, get_physical_core_id(), core_type, static_cast<uint32_t>(block_idx) + 1, 0
        );
        OUT_OF_ORDER_STORE_BARRIER();
        handshake->report_epoch = report_epoch;
    } else {
        handshake->physical_core_id = get_physical_core_id();
        handshake->core_type = core_type;
        OUT_OF_ORDER_STORE_BARRIER();
        handshake->aicore_done = block_idx + 1;
    }
    dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);

    // The rejection slots are available even when the calendar control is malformed.
    auto *requests = reinterpret_cast<__gm__ uint32_t *>(runtime->dev.scheduler_bootstrap.rejected_exit_address);
    const auto admission = percounter_wait_for_admission(
        valid_control ? control : nullptr, block_idx, requests == nullptr ? nullptr : requests + block_idx, *lifecycle,
        previous
    );
    if (admission == PercounterAdmission::Rejected) return;
    if (admission == PercounterAdmission::Start) {
        percounter_observe_data_cache(reinterpret_cast<__gm__ void *>(control));
        write_reg(RegId::COND, AICORE_IDLE_VALUE);
        const auto work_window = run_percounter_lane<Empty>(
            control, block_idx, core_type, lifecycle, binding, TaskProfileCompilation<>::enabled ? &l2_binding : nullptr
        );
        handshake->work_start_cycle = work_window.start_cycle;
        handshake->work_end_cycle = work_window.end_cycle;
        dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dsb((mem_dsb_t)0);
        // A finished lane can be idle for most of the run. Space its SRAM reads
        // so retired lanes do not consume the active workers' notification bandwidth.
        while ((percounter_soc_sram_read(*lifecycle) & AICORE_LIFECYCLE_EXIT_BIT) == 0) {
            const uint64_t poll_start = get_sys_cnt_aicore();
            while (get_sys_cnt_aicore() - poll_start < PERCOUNTER_EXIT_POLL_CYCLES)
                SPIN_WAIT_HINT();
        }
    }
    OUT_OF_ORDER_STORE_BARRIER();
    acknowledge_aicore_cond_nonce_and_wait(
        &reinterpret_cast<__gm__ RuntimeSharedState *>(runtime->dev.shared_state_addr)->teardown_gates[block_idx]
    );
}

}  // namespace
}  // namespace simpler::percounter
