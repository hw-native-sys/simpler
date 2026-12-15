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

// Minimum cycle interval between mid-run EXIT polls on shared SoC SRAM.
inline constexpr uint64_t PERCOUNTER_EXIT_POLL_CYCLES = 384;

struct LaneConfig {
    uint32_t dispatch_replica{0};
    mutable bool defer_enabled{true};
    __gm__ volatile uint64_t *graph_ready_state{nullptr};
    __gm__ ChipSwimlaneActiveHead *profile_head{nullptr};
    ChipSwimlaneAicoreLocalState *profile{nullptr};
    PercounterScalarTrace *scalar{nullptr};
    __gm__ PercounterProfileBuffer *profile_buffer{nullptr};
    __gm__ PercounterTaskTiming *task_records{nullptr};
    uint32_t profile_level{0};
    mutable uint64_t profile_row_begin{0};
    mutable uint32_t profile_row_index{0};
    mutable PercounterWaitObservation profile_wait{};
    mutable uint64_t profile_completion_event{0};

    uint32_t *profile_task_count{nullptr};
    uint32_t *task_dropped{nullptr};
    __gm__ PercounterTaskEvent *task_events{nullptr};
    uint32_t task_event_capacity{0};
    mutable uint32_t task_event_count{0};
    mutable uint32_t task_event_dropped{0};
    mutable PercounterTaskTiming pending_task{};
    mutable bool pending_task_valid{false};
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
        if (cfg.profile_level != 2 || begin == 0) return;
        const uint64_t ready = get_sys_cnt_aicore();
        // A row can acquire a hardware barrier and then check one or more input counters.
        if (cfg.profile_wait.detail == 0) {
            cfg.profile_wait.begin = begin;
        } else if (source == PercounterWaitSource::WaitCalendarBarrier ||
                   source == PercounterWaitSource::AdvanceCalendarBarrier) {
            // This interval includes an earlier check and cannot be assigned to one barrier call.
            source = PercounterWaitSource::HardwareBarrier;
        }
        cfg.profile_wait.ready = ready;
        cfg.profile_wait.detail = static_cast<uint32_t>(source) |
                                  (rounds < (1U << (32 - WAIT_ROUNDS_SHIFT)) ? rounds << WAIT_ROUNDS_SHIFT : 0);
    }
}

inline __aicore__ void percounter_commit_task_timing(const LaneConfig &cfg) {
    if (!cfg.pending_task_valid) return;
    if (cfg.profile_buffer != nullptr) {
        const uint32_t index = *cfg.profile_task_count;
        if (index < cfg.profile_buffer->task_capacity) {
            auto *record = cfg.task_records + index;
            if (cfg.profile_level == 2) {
                auto &l2 = reinterpret_cast<__gm__ PercounterL2TaskTiming *>(cfg.task_records)[index];
                record = &l2.timing;
                l2.l2_row_begin = cfg.profile_row_begin;
                l2.completion_event = cfg.profile_completion_event;
                l2.wait.begin = cfg.profile_wait.begin;
                l2.wait.ready = cfg.profile_wait.ready;
                l2.wait.detail = cfg.profile_wait.detail;
            }
            record->dispatch = cfg.pending_task.dispatch;
            record->start = cfg.pending_task.start;
            if (cfg.profile_level == 2) record->l2_row_index = cfg.profile_row_index;
            else record->finish = cfg.pending_task.finish;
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

template <bool Bounded = false>
inline __aicore__ uint64_t percounter_task_event_clock(const LaneConfig &cfg) {
    if constexpr (Bounded) return get_sys_cnt_aicore();
    if constexpr (task_profile_compiled) {
        if (cfg.task_events != nullptr) return get_sys_cnt_aicore();
    }
    return 0;
}

// L2 recovers these row milestones from its compact task timing records.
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
        record->wait_detail = 0;
        return record;
    }
    return nullptr;
}

template <bool Bounded = false>
inline __aicore__ uint64_t percounter_l2_begin(const LaneConfig &cfg) {
    if constexpr (Bounded) return get_sys_cnt_aicore();
    if constexpr (task_profile_compiled) {
        if (cfg.profile_level == 2) return get_sys_cnt_aicore();
    }
    return 0;
}

template <bool Bounded = false>
inline __aicore__ void
percounter_l2_interval(const LaneConfig &cfg, PercounterTaskEventKind kind, uint64_t entry, uint64_t begin) {
    if constexpr (Bounded) {
        const auto end = get_sys_cnt_aicore();
        auto &record = cfg.task_events[cfg.task_event_count++];
        record.cycles = begin;
        record.entry = entry;
        record.detail = end;
        record.kind = kind;
        record.wait_detail = 0;
    } else if constexpr (task_profile_compiled) {
        if (begin != 0) percounter_record_task_event(cfg, kind, entry, begin, get_sys_cnt_aicore());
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
    uint32_t barrier_count;
    bool valid_task_count;
    bool args_dump_enabled;
    bool calendar_valid;
};

inline __aicore__ void
percounter_warm_calendar_metadata(__gm__ PercounterControl *control, int block_idx, PercounterLaneBinding &binding) {
    const uint64_t offset = binding.calendar_offset;
    if (block_idx < 0 || offset < sizeof(PercounterControl) || offset % alignof(CalendarRangeHeader) != 0 ||
        offset > binding.image_bytes || sizeof(CalendarRangeHeader) > binding.image_bytes - offset)
        return;
    binding.calendar_valid = true;
    const auto *calendar = scheduler_state_at<CalendarRangeHeader>(control, offset);
    const uint64_t max_bytes = binding.image_bytes - offset;
    if (calendar->barrier_count != 0) {
        const uint64_t barrier_offset = calendar->barrier_kinds_offset;
        const uint64_t barrier_bytes = uint64_t{calendar->barrier_count} * sizeof(CalendarBarrierKind);
        if (barrier_offset >= sizeof(CalendarRangeHeader) && barrier_offset % alignof(CalendarBarrierKind) == 0 &&
            barrier_offset <= max_bytes && barrier_bytes <= max_bytes - barrier_offset)
            binding.barrier_count = calendar->barrier_count;
    }
#if defined(__CCE_AICORE__)
    const uint64_t bytes = calendar->source_bytes;
    const uint32_t workers = calendar->worker_count;
    if (bytes >= sizeof(CalendarRangeHeader) && bytes <= max_bytes && static_cast<uint32_t>(block_idx) < workers &&
        calendar->lanes_offset >= sizeof(CalendarRangeHeader) && calendar->lanes_offset % alignof(CalendarLane) == 0 &&
        calendar->lanes_offset <= bytes && uint64_t{workers} * sizeof(CalendarLane) <= bytes - calendar->lanes_offset) {
        auto *preload_base = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ CalendarRangeHeader *>(calendar));
        dc_preload(preload_base, calendar->lanes_offset + static_cast<uint32_t>(block_idx) * sizeof(CalendarLane));
        if (control->graph_invocation_count != 0 && calendar->bootstrap_lane_cut != 0) {
            const uint64_t boot_offset = uint64_t{calendar->lanes_offset} + uint64_t{workers} * sizeof(CalendarLane);
            if (boot_offset <= bytes && uint64_t{workers} * sizeof(CalendarLaneBootstrap) <= bytes - boot_offset) {
                dc_preload(
                    preload_base, boot_offset + static_cast<uint32_t>(block_idx) * sizeof(CalendarLaneBootstrap)
                );
            }
        }
    }
#endif
}

inline __aicore__ PercounterLaneBinding
percounter_prepare_lane_binding(__gm__ PercounterControl *control, int block_idx, uint32_t cluster_count) {
    const uint64_t worker = static_cast<uint64_t>(block_idx);
    const uint64_t group_offset = control->async_groups_offset + worker * sizeof(pto2::resident::AsyncGroupData);
    const uint64_t entries_offset =
        control->async_entries_offset + worker * PERCOUNTER_ASYNC_CAPACITY * sizeof(DeferredCompletionEntry);
    const uint64_t run_epoch = control->async_run_epoch;
    // The host owns these fields. AICPU publishes topology and endpoints at START.
    PercounterLaneBinding binding{};
    if (control->async_groups_offset >= sizeof(PercounterControl)) {
        binding.group =
            percounter_init_async_record(control, block_idx, group_offset, entries_offset, run_epoch, cluster_count);
    }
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
    binding.valid_task_count = control->table_task_count <= control->task_count;
    binding.args_dump_enabled = control->args_dump_offset != 0;
    percounter_warm_calendar_metadata(control, block_idx, binding);
    return binding;
}

#if defined(__CCE_AICORE__)
inline __aicore__ void percounter_preload_calendar_entry(uint64_t function) {
    constexpr uint64_t instruction_window = 2048;
    const auto *code = reinterpret_cast<const void *>(function & ~(instruction_window - 1));
    __cce_scalar::preload(code, 1);
}
#endif

#if defined(__CCE_AICORE__)
inline __aicore__ void percounter_prefetch_arguments(__gm__ DispatchPayload *payload, uint64_t prefetch_word) {
    const auto prefetch = calendar_decode_argument_prefetch(prefetch_word);
#pragma clang loop unroll(disable)
    for (uint32_t offset = 0; offset < prefetch.argument_bytes; offset += CALENDAR_PREFETCH_LINE_BYTES)
        dc_preload(payload->args, offset);

    auto *tensors =
        reinterpret_cast<__gm__ uint64_t *>(reinterpret_cast<uint64_t>(payload->args) - prefetch.tensor_distance);
#pragma clang loop unroll(disable)
    for (uint32_t offset = 0; offset < prefetch.tensor_bytes; offset += sizeof(simpler::hbg::Tensor))
        dc_preload(tensors, offset);
}

inline __aicore__ bool percounter_prefetch_calendar_arguments(const __gm__ CalendarDispatch &dispatch) {
    auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(dispatch.args_address);
    if (payload == nullptr) return false;
    percounter_prefetch_arguments(payload, dispatch.prefetch_word);
    return true;
}
#endif

inline __aicore__ void percounter_set_local_block(const LaneConfig &cfg, uint32_t block, uint32_t blocks) {
    auto *context = cfg.lane_context;
#if defined(__CCE_AICORE__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    // Both fields belong to the same lane. They form the aligned first
    // word in SSBUF and become visible at the original entry fence.
    static_assert(offsetof(PercounterInvocationContext, local) == 0 && offsetof(LocalContext, block_num) == 4);
    static_assert(alignof(PercounterInvocationContext) >= 8 && sizeof(LocalContext) == sizeof(uint64_t));
    using Word __attribute__((may_alias)) = uint64_t;
    auto *out = reinterpret_cast<PERCOUNTER_SSBUF volatile Word *>(&context->local);
    const uint64_t value = block | (uint64_t{blocks} << 32);
    percounter_scalar_memory_issue(ProfilePhase::SsbufStore, 1, [=]() __aicore__ {
        *out = value;
    });
#else
    percounter_ssbuf_store_field(&context->local.block_idx, static_cast<int32_t>(block));
    percounter_ssbuf_store_field(&context->local.block_num, static_cast<int32_t>(blocks));
#endif
}

template <bool RecordDiagnostics, bool PlainCalls>
inline __aicore__ bool percounter_prepare_kernel_call(
    const LaneConfig &cfg, const __gm__ CalendarDispatch &dispatch, const __gm__ CalendarExecutionExtra *extra,
    uint32_t block, uint32_t blocks, uint16_t row_flags, uint64_t entry, CalendarKernelCall &call,
    uint64_t prefetched_entry, bool arguments_prefetched
) {
    ProfileScope scope(cfg.scalar, ProfilePhase::LoadBinding, entry);
    const uint64_t function = prefetched_entry != 0 ? prefetched_entry : dispatch.kernel_entry;
    auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(dispatch.args_address);
    if (function == 0 || payload == nullptr) {
        percounter_fail(
            cfg, SchedulerGraphResult::INVALID_CALLABLE, PlainCalls ? dispatch.profile_task_id : extra->task_id,
            row_flags & CALENDAR_EXEC_ROLE_MASK
        );
        return false;
    }
#if defined(__CCE_AICORE__)
    constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
    if (!prefetched_entry && (row_flags & synchronized) != 0) {
        // Fetch the 2 KiB instruction window containing the resolved entry
        // while this lane is still preparing its arguments and waiting for inputs.
        percounter_preload_calendar_entry(function);
    }
#endif
#if defined(__CCE_AICORE__)
    if (!arguments_prefetched) percounter_prefetch_arguments(payload, dispatch.prefetch_word);
#endif
    call.kernel = reinterpret_cast<PercounterKernelFunc>(function);
    call.arguments = reinterpret_cast<__gm__ int64_t *>(payload->args);
    if (RecordDiagnostics && __builtin_expect(cfg.task_timing_slots != nullptr, false)) {
        const int32_t timing_slot = extra->timing_slot;
        if (timing_slot >= 0 && timing_slot < NUM_TASK_TIMING_SLOTS)
            call.timing_slot = cfg.task_timing_slots + timing_slot;
    }
    percounter_set_local_block(cfg, block, blocks);
    return true;
}

// Reuse the original task allocation only when the entire lane fits the
// larger window records. Keep the ordinary checked writer for smaller
// buffers, deferred calls and control rows. Reserve space for the exit
// wait and lookahead in addition to the per-row event budget.
inline __aicore__ bool percounter_can_write_plain_l2(const LaneConfig &cfg, uint32_t rows, uint32_t flags) {
    // The recorded-window publisher walks the fixed 88-byte task array.
    // Only the host exporter knows about the extra launch-window timestamps.
    if (SIMPLER_GET_DFX_FLAG(flags, SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW)) return false;
    return cfg.profile_level == 2 && cfg.profile == nullptr && cfg.profile_buffer != nullptr &&
           cfg.profile_task_count != nullptr && cfg.task_records != nullptr && cfg.task_events != nullptr &&
           *cfg.profile_task_count == 0 &&
           uint64_t{rows} * sizeof(PercounterWindowTiming) <=
               uint64_t{cfg.profile_buffer->task_capacity} * sizeof(PercounterL2TaskTiming) &&
           cfg.task_event_count + 12ULL * rows + 8 <= cfg.task_event_capacity;
}

inline __aicore__ void percounter_prefetch_l2_records(const LaneConfig &cfg, bool has_next) {
#if defined(__CCE_AICORE__)
    if (has_next) {
        auto *rows = reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records);
        auto *line = reinterpret_cast<__gm__ uint64_t *>(rows + *cfg.profile_task_count + 1);
        dc_preload(line, 0);
        dc_preload(line, 64);
    }
    auto *line = reinterpret_cast<__gm__ uint64_t *>(cfg.task_events + cfg.task_event_count + 3);
    dc_preload(line, 0);
    dc_preload(line, 64);
#endif
}

inline __aicore__ void
percounter_commit_plain_l2(const LaneConfig &cfg, uint64_t entry, uint64_t dispatch, uint64_t start, uint64_t end) {
    auto &index = *cfg.profile_task_count;
    auto *rows = reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records);
    auto &row = rows[index++].row;
    row.timing.dispatch = dispatch;
    row.timing.start = start;
    row.timing.l2_row_index = cfg.profile_row_index;
    // The host derives the logical task token from entry and the
    // invocation table. Recorded-window collection uses its own writer.
    row.timing.entry = entry;
    row.timing.kernel_end = end;
    row.completion_event = cfg.profile_completion_event;
    row.l2_row_begin = cfg.profile_row_begin;
    if (cfg.profile_wait.detail) {
        row.wait.begin = cfg.profile_wait.begin;
        row.wait.ready = cfg.profile_wait.ready;
    }
    row.wait.detail = cfg.profile_wait.detail;
}

template <bool RecordDiagnostics, bool PlainL2 = false, typename AcquireInputs, typename OnReturn>
inline __aicore__ bool percounter_run_task(
    const LaneConfig &cfg, const CalendarKernelCall &call, const __gm__ CalendarExecutionExtra *extra, uint64_t entry,
    __gm__ CalendarTiming *calendar_timing, __gm__ CalendarPmuCell *pmu, bool timing_enabled, bool inputs_ordered,
    bool record_window_end, AcquireInputs &&acquire_inputs, OnReturn &&on_return
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::ExecuteLane, entry);
    const uint64_t receive_time = task_profile_compiled || timing_enabled ? get_sys_cnt_aicore() : 0;
    // A MIX leader can order its inputs before publishing release.
    if (!inputs_ordered) percounter_memory_barrier();
    __gm__ ChipSwimlaneAicoreTaskRecord *record = nullptr;
    if (RecordDiagnostics && !PlainL2 && cfg.profile != nullptr) {
        record = chip_swimlane_aicore_wait_task_record(cfg.profile_head, cfg.profile);
        if (record == nullptr) {
            percounter_fail(cfg, SchedulerGraphResult::TIMEOUT);
            return false;
        }
    }

    if (!acquire_inputs()) return false;
    if (pmu != nullptr) pmu_aicore_begin();
    const bool first_kernel = cfg.work_window.start_cycle == 0;
    auto *slot = call.timing_slot;
    const uint64_t start_time =
        timing_enabled || slot != nullptr || first_kernel || calendar_timing != nullptr ? get_sys_cnt_aicore() : 0;
    if (first_kernel) cfg.work_window.start_cycle = start_time;
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) ++cfg.scalar->depth;
    }
#if defined(__CCE_AICORE__)
    init_incore_registers();
#else
    init_incore_state(cfg.cluster_lane != 0);
#endif
    call.kernel(call.arguments);
    const uint64_t kernel_end = timing_enabled || slot != nullptr ? get_sys_cnt_aicore() : 0;
    if (pmu != nullptr) pmu_aicore_end();
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) --cfg.scalar->depth;
    }
    // Finish writing kernel outputs before any completion can be published.
    {
        ProfileScope fence_scope(cfg.scalar, ProfilePhase::OutputFence, entry);
        OUT_OF_ORDER_STORE_BARRIER();
    }
    const uint64_t end_time =
        record_window_end || calendar_timing != nullptr || (!PlainL2 && timing_enabled) ? get_sys_cnt_aicore() : 0;
    if (record_window_end) cfg.work_window.end_cycle = end_time;
    on_return();
    if constexpr (PlainL2) {
        percounter_commit_plain_l2(cfg, entry, receive_time, start_time, kernel_end);
        return true;
    }
    if (slot != nullptr && kernel_end > start_time) {
        if (start_time < slot->dispatch_cycle) slot->dispatch_cycle = start_time;
        if (kernel_end > slot->finish_cycle) slot->finish_cycle = kernel_end;
    }
    if (calendar_timing != nullptr) {
        calendar_timing->start = start_time;
        calendar_timing->end = end_time;
    }
    if (pmu != nullptr) {
        pmu_aicore_read_counters(cfg.pmu_reg_base, pmu->counters, &pmu->total_cycles);
        pmu->publication = CalendarPmuPublication::Executed;
    }
    if (RecordDiagnostics && timing_enabled) {
        cfg.pending_task.kernel_end = kernel_end;
        cfg.pending_task.entry = entry;
        cfg.pending_task.finish = end_time;
        cfg.pending_task.dispatch = receive_time;
        cfg.pending_task.start = start_time;
        const TaskId token = TaskId::make_global(static_cast<int32_t>(extra->task_id));
        TaskId::assign(cfg.pending_task.task_token, token);
        cfg.pending_stream_record = record;
        cfg.pending_task_valid = true;
    }
    return true;
}

inline __aicore__ void percounter_clear_mix_signal() {
    auto *region = percounter_ssbuf_region(platform_ssbuf_hardware_base_address());
    percounter_ssbuf_store_field(&region->cube_progress, uint32_t{0});
    percounter_ssbuf_store_field(&region->cube_exit, uint32_t{0});
    for (auto &ordinal : region->vector_progress)
        percounter_ssbuf_store_field(&ordinal, uint32_t{0});
    auto &signal = region->mix;
    for (uint32_t lane = 0; lane < PLATFORM_CORES_PER_BLOCKDIM; ++lane) {
        percounter_ssbuf_store_field(&signal.arrive[lane], uint32_t{0});
        percounter_ssbuf_store_field(&signal.release[lane], uint32_t{0});
    }
    percounter_memory_barrier();
}

#include "calendar_args_dump.h"
#include "calendar_loop.h"

enum class CalendarLaunchStage : uint8_t { None = 0, Full = 1 };

struct CalendarLaunchPlan {
    const __gm__ CalendarRangeHeader *calendar{nullptr};
    const __gm__ CalendarLane *lane{nullptr};
    const __gm__ CalendarExecutionRow *rows{nullptr};
    uint32_t count{0};
    uint32_t replica{0};
    CalendarLaunchStage stage{CalendarLaunchStage::None};
    bool warm_first_row{false};
    bool preload_single_callable{false};
    bool prefetch_arguments{false};
};

inline __aicore__ bool percounter_estimate_dispatch_replica(
    int32_t cluster_index, uint32_t physical_core_id, uint32_t cluster_count, uint32_t &replica_out
) {
    constexpr uint32_t copies = CALENDAR_DISPATCH_REPLICAS / PLATFORM_NUM_DIES;
    constexpr uint32_t lanes_per_die = PLATFORM_AICORE_PER_DIE * PLATFORM_CORES_PER_BLOCKDIM;
    const uint32_t die = physical_core_id / lanes_per_die;
    if (die >= PLATFORM_NUM_DIES || cluster_count == 0 || cluster_index < 0 ||
        static_cast<uint32_t>(cluster_index) >= cluster_count)
        return false;
    if (cluster_count > PLATFORM_AICORE_PER_DIE) {
        const uint32_t logical = static_cast<uint32_t>(cluster_index) * CALENDAR_DISPATCH_REPLICAS / cluster_count;
        if (logical / copies == die) {
            replica_out = logical;
            return true;
        }
    }
    const uint32_t local = physical_core_id % lanes_per_die;
    const uint32_t local_cluster =
        local < PLATFORM_AICORE_PER_DIE ? local : (local - PLATFORM_AICORE_PER_DIE) / PLATFORM_AIV_CORES_PER_BLOCKDIM;
    const uint32_t per_die_clusters =
        cluster_count >= PLATFORM_NUM_DIES ? cluster_count / PLATFORM_NUM_DIES : cluster_count;
    const uint32_t split = per_die_clusters > 0 && per_die_clusters < PLATFORM_AICORE_PER_DIE ?
                               (per_die_clusters + 1U) / 2U :
                               PLATFORM_AICORE_PER_DIE / 2U;
    replica_out = die * copies + (local_cluster >= split ? 1U : 0U);
    return true;
}

inline __aicore__ bool percounter_admit_staged_replica(uint32_t staged_replica, uint32_t actual_replica) {
    return actual_replica < CALENDAR_DISPATCH_REPLICAS && actual_replica == staged_replica;
}

// Host-authored metadata and ordinary dispatches in [0, source_bytes) are
// immutable before START. Replica 1..3 argument copies reside in Host-staged
// state, while Replica 0 points to the execution image restored before START.
static inline __aicore__ CalendarLaunchPlan percounter_plan_launch_window(
    const LaneConfig &cfg, const PercounterLaneBinding &binding, uint32_t worker, uint32_t physical_core_id
) {
    CalendarLaunchPlan plan{};
    if (!binding.calendar_valid || binding.profiling_level || cfg.pmu_reg_base || cfg.task_timing_slots ||
        cfg.args_dump_enabled || !binding.valid_task_count || cfg.aiv_per_cluster != PLATFORM_AIV_CORES_PER_BLOCKDIM ||
        cfg.cluster_index < 0 || cfg.cluster_count == 0)
        return plan;
    const auto *header = scheduler_state_at<CalendarRangeHeader>(cfg.control, binding.calendar_offset);
    const uint64_t max_bytes = binding.image_bytes - binding.calendar_offset;
    const uint64_t source_bytes = header->source_bytes;
    const uint64_t exec_bytes = header->execution_bytes;
    if (header->has_deferred_tasks || source_bytes < sizeof(CalendarRangeHeader) || source_bytes > max_bytes ||
        exec_bytes < source_bytes || exec_bytes > max_bytes ||
        header->worker_count != cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM || worker >= header->worker_count)
        return plan;
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(header);
    const auto *lanes =
        percounter_calendar_table<CalendarLane>(image, source_bytes, header->lanes_offset, header->worker_count);
    if (!lanes) return plan;
    const auto &lane = lanes[worker];
    const uint64_t stride = lane.dispatch_replica_stride;
    const uint32_t total = lane.row_count;
    if (!stride || !total || lane.diagnostics_offset) return plan;
    uint32_t replica = 0;
    if (!percounter_estimate_dispatch_replica(cfg.cluster_index, physical_core_id, cfg.cluster_count, replica))
        return plan;

    const bool has_graph = cfg.control->graph_invocation_count != 0;
    const __gm__ CalendarExecutionRow *rows = nullptr;
    uint32_t available_rows = total;
    if (!has_graph) {
        if (header->boundary_count || header->patch_offset) return plan;
        rows = percounter_calendar_table<CalendarExecutionRow>(image, source_bytes, lane.rows_offset, total);
    } else {
        if (!header->bootstrap_lane_cut) return plan;
        const uint64_t boot_offset =
            uint64_t{header->lanes_offset} + uint64_t{header->worker_count} * sizeof(CalendarLane);
        if (boot_offset > source_bytes) return plan;
        const auto *boot_lanes = percounter_calendar_table<CalendarLaneBootstrap>(
            image, source_bytes, static_cast<uint32_t>(boot_offset), header->worker_count
        );
        if (!boot_lanes) return plan;
        const auto &boot = boot_lanes[worker];
        available_rows = boot.row_count;
        if (!available_rows || available_rows > total || boot.diagnostics_offset) return plan;
        rows = percounter_calendar_table<CalendarExecutionRow>(image, source_bytes, boot.rows_offset, available_rows);
    }
    if (!rows) return plan;

    if (has_graph && header->initial_graph_invocation != 0) {
        plan.calendar = header;
        plan.lane = &lane;
        plan.rows = rows;
        plan.preload_single_callable = true;
        return plan;
    }

    if (replica != 0 && stride > source_bytes / replica) return plan;
    const uint64_t displacement = uint64_t{replica} * stride;
    if (displacement >= source_bytes) return plan;
    const auto fits_dispatch = [&](const __gm__ CalendarExecutionRow &row) __aicore__ {
        const uint64_t offset = calendar_dispatch_offset(row.dispatch_and_barriers);
        return offset >= sizeof(CalendarRangeHeader) && offset <= source_bytes - displacement &&
               sizeof(CalendarDispatch) <= source_bytes - displacement - offset &&
               (offset + displacement) % alignof(CalendarDispatch) == 0;
    };
    if (!has_graph && !header->progress_notify && total <= CALENDAR_WINDOW_SIZE && total == lane.business_end &&
        calendar_window_length(rows[0]) == total) {
        bool all_window = true;
        for (uint32_t i = 0; i < total; ++i) {
            if (!percounter_window_row(rows[i]) || !fits_dispatch(rows[i])) {
                all_window = false;
                break;
            }
        }
        if (all_window) {
            plan.calendar = header;
            plan.lane = &lane;
            plan.rows = rows;
            plan.count = total;
            plan.replica = replica;
            plan.stage = CalendarLaunchStage::Full;
            plan.prefetch_arguments = replica != 0;
            return plan;
        }
    }
    constexpr uint16_t non_call = CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE;
    if (!calendar_row_is_sync_all(rows[0].flags) && !(rows[0].flags & non_call) && fits_dispatch(rows[0])) {
        plan.calendar = header;
        plan.lane = &lane;
        plan.rows = rows;
        plan.replica = replica;
        plan.warm_first_row = true;
        plan.prefetch_arguments = replica != 0;
    }
    return plan;
}

struct DefaultLaunchStageOps {
    __aicore__ void preload_dispatch(const __gm__ uint8_t *base, uint64_t offset) const {
#if defined(__CCE_AICORE__)
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(base) + offset), 0);
#else
        (void)base;
        (void)offset;
#endif
    }

    __aicore__ void preload_entry(uint64_t function) const {
#if defined(__CCE_AICORE__)
        percounter_preload_calendar_entry(function);
#else
        (void)function;
#endif
    }

    __aicore__ void prefetch_arguments(__gm__ DispatchPayload *payload, uint64_t prefetch_word) const {
#if defined(__CCE_AICORE__)
        percounter_prefetch_arguments(payload, prefetch_word);
#else
        (void)payload;
        (void)prefetch_word;
#endif
    }
};

// Stage a complete plain window or pre-warm the first launch row before START.
template <typename StageOps = DefaultLaunchStageOps>
static inline __aicore__ bool percounter_stage_launch_window_with_ops(
    LaneConfig &cfg, const PercounterLaneBinding &binding, uint32_t worker, uint32_t physical_core_id,
    CalendarLaunchWindow &window, StageOps ops = {}
) {
    const auto plan = percounter_plan_launch_window(cfg, binding, worker, physical_core_id);
    if (plan.stage == CalendarLaunchStage::None) {
        if (plan.preload_single_callable) {
            if (cfg.control->callable_addresses_address != 0 &&
                cfg.control->callable_addresses_address % alignof(uint64_t) == 0 &&
                cfg.control->callable_addresses_count == 1) {
                const uint64_t entry =
                    *reinterpret_cast<const __gm__ uint64_t *>(cfg.control->callable_addresses_address);
                if (entry != 0) ops.preload_entry(entry);
            }
        } else if (plan.warm_first_row) {
            const auto *image = reinterpret_cast<const __gm__ uint8_t *>(plan.calendar);
            const auto *base = image + uint64_t{plan.replica} * plan.lane->dispatch_replica_stride;
            const uint64_t offset = calendar_dispatch_offset(plan.rows[0].dispatch_and_barriers);
            ops.preload_dispatch(base, offset);
            const auto *dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(base + offset);
            const uint64_t entry = dispatch->kernel_entry;
            if (entry != 0) ops.preload_entry(entry);
            if (plan.prefetch_arguments) {
                auto *payload = reinterpret_cast<__gm__ DispatchPayload *>(dispatch->args_address);
                if (payload != nullptr) ops.prefetch_arguments(payload, dispatch->prefetch_word);
            }
        }
        return false;
    }
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(plan.calendar);
    const auto *base = image + uint64_t{plan.replica} * plan.lane->dispatch_replica_stride;
    const auto *rows = plan.rows;
    for (uint32_t i = 0; i < plan.count; ++i) {
        const uint64_t offset = calendar_dispatch_offset(rows[i].dispatch_and_barriers);
        ops.preload_dispatch(base, offset);
    }
    if (percounter_bind_window(
            base, rows, plan.count, 0, false, window.calls, &window.first_prefetch, nullptr, nullptr, 0,
            plan.prefetch_arguments, ops
        ) != plan.count)
        return false;
    if (plan.prefetch_arguments) {
        ops.prefetch_arguments(
            reinterpret_cast<__gm__ DispatchPayload *>(window.calls[0].arguments), window.first_prefetch
        );
    }
    window.calendar = plan.calendar;
    window.lane = plan.lane;
    window.count = plan.count;
    window.replica = plan.replica;
    return true;
}

template <typename PrefetchFirst, typename IssueWindow, typename RunFallback>
inline __aicore__ AicoreWorkWindow percounter_dispatch_staged_window(
    bool staged, const CalendarLaunchWindow &window, uint32_t actual_replica, LaneConfig &cfg,
    __gm__ volatile uint32_t *lifecycle, PrefetchFirst &&prefetch_first, IssueWindow &&issue_window,
    RunFallback &&run_fallback
) {
    if (staged && percounter_admit_staged_replica(window.replica, actual_replica)) {
        cfg.dispatch_replica = actual_replica;
        cfg.lifecycle_notify = lifecycle;
        if (actual_replica == 0) {
            prefetch_first(
                reinterpret_cast<__gm__ DispatchPayload *>(window.calls[0].arguments), window.first_prefetch
            );
        }
        return issue_window();
    }
    return run_fallback();
}

#if defined(__CCE_AICORE__)
// Stage a complete plain window or pre-warm the first launch row before START.
static inline __attribute__((noinline, cold)) __aicore__ bool percounter_stage_launch_window(
    LaneConfig &cfg, const PercounterLaneBinding &binding, uint32_t worker, CalendarLaunchWindow &window
) {
    return percounter_stage_launch_window_with_ops(cfg, binding, worker, get_physical_core_id(), window);
}
#endif

// Only Host-authored data and this lane's private SSBUF context are needed here.
// Do not touch the AICPU's replica map or assembled Graph rows before START.
inline __aicore__ void percounter_prepare_lane_context(
    LaneConfig &cfg, __gm__ PercounterControl *control, int block_idx, const PercounterLaneBinding &binding,
    SchedulerClusterCoordinate coordinate, uint32_t cluster_count, uint32_t aiv_per_cluster
) {
    cfg.barrier_count = binding.barrier_count;
    cfg.control = control;
    cfg.task_timing_slots = binding.task_timing_slots;
    cfg.counters = binding.counters;
    cfg.task_count = binding.task_count;
    cfg.async_group = binding.group;
    cfg.async_entries = scheduler_state_at<DeferredCompletionEntry>(control, binding.entries_offset);
    cfg.async_completions = binding.async_completions;
    cfg.async_completion_capacity = binding.async_completion_capacity;
    cfg.cluster_index = coordinate.cluster_index;
    cfg.cluster_lane = coordinate.cluster_lane;
    cfg.cluster_count = static_cast<uint32_t>(cluster_count);
    cfg.aiv_per_cluster = static_cast<uint32_t>(aiv_per_cluster);
    if (coordinate.cluster_lane != 0 && control->urma.count != 0) {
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
    if (control->graph_invocation_count != 0 && coordinate.cluster_index >= 0 &&
        static_cast<uint32_t>(coordinate.cluster_index) < SCHEDULER_CLUSTER_CAPACITY) {
        const uint64_t prepare_offset = control->graph_prepare_offset;
        if (prepare_offset >= sizeof(PercounterControl) && prepare_offset % alignof(PercounterGraphPrepare) == 0 &&
            prepare_offset <= binding.image_bytes &&
            sizeof(PercounterGraphPrepare) <= binding.image_bytes - prepare_offset) {
            cfg.graph_ready_state = &scheduler_state_at<PercounterGraphPrepare>(control, prepare_offset)
                                         ->cluster_ready[coordinate.cluster_index]
                                         .state;
        }
    }
    cfg.args_dump_enabled = binding.args_dump_enabled;
    if (SIMPLER_GET_DFX_FLAG(get_aicore_profiling_flag(), SIMPLER_DFX_FLAG_PMU))
        cfg.pmu_reg_base = get_aicore_pmu_reg_base();
}

template <bool Empty, bool Early>
inline __aicore__ AicoreWorkWindow run_percounter_lane(
    __gm__ PercounterControl *control, int block_idx, CoreType core_type, __gm__ volatile uint32_t *lifecycle_notify,
    const PercounterLaneBinding &binding, LaneConfig &cfg
) {
    // Host-built configuration is already cached, and AICPU's topology sector at
    // the tail of PercounterControl is untouched before START; use cached loads here.
    const bool is_aic = core_type == CoreType::AIC;
    SchedulerClusterCoordinate coordinate{-1, -1};
    const uint64_t cluster_count = control->cluster_count;
    const uint64_t aiv_per_cluster = control->aiv_per_cluster;
    bool valid;
    if constexpr (Early) {
        valid =
            cfg.lane_context != nullptr && cluster_count == cfg.cluster_count && aiv_per_cluster == cfg.aiv_per_cluster;
        coordinate = {cfg.cluster_index, cfg.cluster_lane};
    } else {
        valid = scheduler_cluster_coordinate_from_worker(
            block_idx, is_aic, static_cast<int32_t>(cluster_count), static_cast<int32_t>(aiv_per_cluster), &coordinate
        );
    }
    if (!valid) {
        // A lane outside the topology the AICPU published has no payload slot.
        percounter_gm_compare_exchange(
            control->lane_error, uint64_t{0}, static_cast<uint64_t>(SchedulerGraphResult::INVALID_ARGUMENTS)
        );
        return {};
    }

    if constexpr (Empty) return {};

    cfg.dispatch_replica = control->dispatch_replica_by_worker[block_idx];
    cfg.lifecycle_notify = lifecycle_notify;
    PercounterScalarTrace scalar{};
    PercounterScalarBinding scalar_binding;
    uint32_t task_count = 0;
    uint32_t task_dropped = 0;
    const uint64_t level = binding.profiling_level;
    if (level >= 2) {
        cfg.profile_level = static_cast<uint32_t>(level);
        auto *profiling = reinterpret_cast<__gm__ uint8_t *>(control->profiling_address);
        cfg.profile_buffer =
            scheduler_state_at<PercounterProfileBuffer>(profiling, control->profile_buffers_offset) + block_idx;
        cfg.task_records = scheduler_state_at<PercounterTaskTiming>(profiling, cfg.profile_buffer->task_records_offset);
        cfg.profile_task_count = &task_count;
        cfg.task_dropped = &task_dropped;
        if constexpr (TaskProfileCompilation<>::enabled) cfg.profile_buffer->window_l2 = 0;
        cfg.profile_buffer->worker_id = block_idx;
        cfg.profile_buffer->physical_core_id = get_physical_core_id();
        cfg.profile_buffer->core_type = static_cast<int32_t>(core_type);
        cfg.profile_buffer->cluster_index = coordinate.cluster_index;
        cfg.profile_buffer->cluster_lane = coordinate.cluster_lane;
        if constexpr (task_profile_compiled) {
            cfg.task_events =
                scheduler_state_at<PercounterTaskEvent>(profiling, cfg.profile_buffer->event_records_offset);
            cfg.task_event_capacity = cfg.profile_buffer->event_capacity;
        }
        if constexpr (profile_compiled) {
            if (level >= 3) {
                scalar.buffer = cfg.profile_buffer;
                scalar.records = scheduler_state_at<uint64_t>(profiling, scalar.buffer->scalar_records_offset);
                scalar.window_start = percounter_scalar_clock();
                scalar.function_min_cycles = level >= 4 ? 0 : PLATFORM_PROF_SYS_CNT_FREQ / 1000000;
                cfg.scalar = &scalar;
                if (level >= 4) scalar_binding.attach(&scalar);
            }
        }
    }
    ProfileScope setup_scope(cfg.scalar, ProfilePhase::LaneSetup);
    if constexpr (!Early) {
        percounter_prepare_lane_context(cfg, control, block_idx, binding, coordinate, cluster_count, aiv_per_cluster);
    }
    if (!binding.valid_task_count) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_TASK_COUNT);
        return {};
    }
#if defined(__CPU_SIM)
    if (!percounter_bind_sim_context(cfg.lane_context)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return {};
    }
#endif
    ChipSwimlaneAicoreLocalState profile{};
    if (level == 1 && SIMPLER_GET_DFX_FLAG(get_aicore_profiling_flag(), SIMPLER_DFX_FLAG_CHIP_SWIMLANE)) {
        cfg.profile_head = get_chip_swimlane_aicore_head();
        if (cfg.profile_head != nullptr) cfg.profile = &profile;
    }
    setup_scope.close();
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
        cfg.profile_buffer->task_committed = task_count;
        cfg.profile_buffer->task_dropped = task_dropped;
        auto *records = reinterpret_cast<__gm__ uint8_t *>(cfg.task_records);
        const uint64_t stride = TaskProfileCompilation<>::enabled && cfg.profile_buffer->window_l2 ?
                                    sizeof(PercounterWindowTiming) :
                                    percounter_task_record_bytes(level);
        for (uint64_t offset = 0; offset < uint64_t{task_count} * stride; offset += 64)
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

// Only a worker rejected by this launch may leave without echoing EXIT in its report.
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
    uint32_t previous, uint32_t *start_word = nullptr, const PERCOUNTER_SSBUF volatile uint32_t *inbox = nullptr,
    uint32_t *exit_signal_out = nullptr
) {
    // A worker that first samples the already-published EXIT has no later
    // transition to wait for. The launch-cleared slot disambiguates a retained EXIT.
    if (request != nullptr && percounter_ack_rejected_exit(*request, previous)) return PercounterAdmission::Rejected;
    // The timeout is bypass-loaded. START acquires the remaining launch image.
    const uint64_t timeout_cycles = control != nullptr ? percounter_gm_read(control->scheduler_timeout_cycles) : 0;
    const uint64_t ready_wait_start = get_sys_cnt_aicore();
    const uint64_t poll_cycles = inbox != nullptr ? 16U : 24U + 2U * (static_cast<uint32_t>(block_idx) % 16U);
    uint32_t polls = 0;
    bool timed_out = false;
    for (;;) {
        // The AIC relays START but never EXIT. A changed inbox is only a hint:
        // a late AIV must observe any intervening EXIT before entering a hardware wait.
        // Also sample SRAM periodically if discovery failed before the relay.
        const bool unchanged =
            inbox != nullptr && (++polls & 63U) != 0 && percounter_ssbuf_load_field(inbox) == previous;
        const uint32_t signal = unchanged ? previous : percounter_soc_sram_read(lifecycle);
        if (signal != previous) {
            if (signal & AICORE_LIFECYCLE_EXIT_BIT) {
                if (request != nullptr && percounter_ack_rejected_exit(*request, signal))
                    return PercounterAdmission::Rejected;
                if (exit_signal_out != nullptr) *exit_signal_out = signal;
                return PercounterAdmission::Retire;
            }
            if (control != nullptr && !timed_out) {
                percounter_memory_barrier();
                if (start_word) *start_word = signal;
                return PercounterAdmission::Start;
            }
        }
        if (control != nullptr && !timed_out &&
            scheduler_watchdog_expired(ready_wait_start, get_sys_cnt_aicore(), timeout_cycles)) {
            percounter_gm_compare_exchange(
                control->lane_error, uint64_t{0}, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT)
            );
            timed_out = true;
        }
        const uint64_t poll_start = get_sys_cnt_aicore();
        do {
            SPIN_WAIT_HINT();
        } while (get_sys_cnt_aicore() - poll_start < poll_cycles);
    }
}

inline __aicore__ void percounter_store_retired_lifecycle(__gm__ volatile uint32_t *slot, uint32_t value) {
#if defined(__CCE_AICORE__)
    *slot = value;
#else
    __atomic_store_n(slot, value, __ATOMIC_RELEASE);
#endif
}

/**
 * A percounter AICore, from its startup report to its GM exit acknowledgement.
 *
 * A lane admitted by START derives its retirement word from that generation.
 * A lane retired before START echoes the observed EXIT word. Both wait on
 * `post_close_release` after publishing their acknowledgement.
 */
template <bool Empty = false>
inline __aicore__ void percounter_aicore_execute(__gm__ Runtime *runtime, int block_idx, CoreType core_type) {
    __gm__ RuntimeSharedState *shared_state =
        reinterpret_cast<__gm__ RuntimeSharedState *>(runtime->dev.shared_state_addr);
    __gm__ Handshake *handshake = (__gm__ Handshake *)(&shared_state->workers[block_idx]);
    __gm__ AicoreTeardownControl *teardown_gate = &shared_state->teardown_gates[block_idx];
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
    const int32_t clusters = runtime->dev.worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    if (valid_control) {
        const int32_t vector_rank = block_idx - clusters;
        // START follows discovery of every lane. The V0 report includes the
        // completion of this cluster's SSBUF initialization.
        if (core_type == CoreType::AIV && vector_rank >= 0 && vector_rank % PLATFORM_AIV_CORES_PER_BLOCKDIM == 0 &&
            percounter_gm_read(control->requires_mix_init) != 0)
            percounter_clear_mix_signal();
    }

#if defined(__DAV_VEC__)
    // Clear each AIV's mailbox before the report that permits publication of START.
    auto *inbox = &percounter_ssbuf_region(platform_ssbuf_hardware_base_address())->start[get_subblockid()];
    percounter_ssbuf_store_field(inbox, previous);
    percounter_memory_barrier();
#else
    constexpr auto inbox = nullptr;
#endif
    handshake->work_start_cycle = 0;
    handshake->work_end_cycle = 0;
    handshake->aicpu_ready = 0;
    handshake->task = 0;
    handshake->physical_core_id = get_physical_core_id();
    handshake->core_type = core_type;
    percounter_store_retired_lifecycle(&handshake->retired_lifecycle, 0);
    publish_aicore_ready(&handshake->aicore_done, block_idx + 1);
    dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);

    LaneConfig cfg{};
    uint32_t launch_signal = 0;
#if defined(__CCE_AICORE__)
    CalendarLaunchWindow window;
    bool staged = false;
    constexpr bool early = !Empty && !task_profile_compiled;
#else
    constexpr bool early = false;
#endif
    PercounterLaneBinding binding{};
    if (valid_control) {
        percounter_observe_data_cache(reinterpret_cast<__gm__ void *>(control));
        if constexpr (!Empty)
            binding = percounter_prepare_lane_binding(control, block_idx, static_cast<uint32_t>(clusters));

        if constexpr (early) {
            SchedulerClusterCoordinate coordinate{-1, -1};
            if (scheduler_cluster_coordinate_from_worker(
                    block_idx, core_type == CoreType::AIC, clusters, PLATFORM_AIV_CORES_PER_BLOCKDIM, &coordinate
                )) {
                percounter_prepare_lane_context(
                    cfg, control, block_idx, binding, coordinate, clusters, PLATFORM_AIV_CORES_PER_BLOCKDIM
                );
#if defined(__CCE_AICORE__)
                staged = percounter_stage_launch_window(cfg, binding, block_idx, window);
#endif
            }
        }
    }

    // The rejection slots are available even when the calendar control is malformed.
    auto *requests = reinterpret_cast<__gm__ uint32_t *>(runtime->dev.scheduler_bootstrap.rejected_exit_address);
    uint32_t exit_signal = 0;
    const auto admission = percounter_wait_for_admission(
        valid_control ? control : nullptr, block_idx, requests == nullptr ? nullptr : requests + block_idx, *lifecycle,
        previous, &launch_signal, inbox, &exit_signal
    );
    if (admission == PercounterAdmission::Rejected) {
        // Discovery has closed without assigning this lane a retirement owner.
        // Withdraw its report before returning so a replay must wait for its own lane.
        publish_aicore_ready(&handshake->aicore_done, 0);
        dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
        dsb((mem_dsb_t)0);
        return;
    }
    AicoreWorkWindow work_window{};
    if (admission == PercounterAdmission::Start) {
#if defined(__DAV_CUBE__)
        auto *cluster = percounter_ssbuf_region(platform_ssbuf_hardware_base_address());
        percounter_ssbuf_store_field(&cluster->start[0], launch_signal);
        percounter_ssbuf_store_field(&cluster->start[1], launch_signal);
#endif
#if defined(__CCE_AICORE__)
        const uint32_t actual_replica = staged ? control->dispatch_replica_by_worker[block_idx] : 0U;
#endif
        write_reg(RegId::COND, AICORE_IDLE_VALUE);
#if defined(__CCE_AICORE__)
        // START certifies the full worker count checked against the header.
        // The staged calls need no topology-dependent Graph patching.
        work_window = percounter_dispatch_staged_window(
            staged, window, actual_replica, cfg, lifecycle,
            [&](__gm__ DispatchPayload *payload, uint64_t prefetch_word) __aicore__ {
                percounter_prefetch_arguments(payload, prefetch_word);
            },
            [&]() __aicore__ {
                percounter_ssbuf_store_field(&cfg.lane_context->global.async_present, uint32_t{0});
                if (percounter_issue_window(cfg, window.calls, window.count, true, CalendarBarrierKind::None)) {
                    const auto &lane = *window.lane;
                    percounter_calendar_wait_exit(
                        cfg, reinterpret_cast<const __gm__ uint8_t *>(window.calendar),
                        window.calendar->execution_bytes, lane.exit_wait_offset, lane.exit_wait_count
                    );
                }
                return cfg.work_window;
            },
            [&]() __aicore__ {
                return run_percounter_lane<Empty, early>(control, block_idx, core_type, lifecycle, binding, cfg);
            }
        );
#else
        work_window = run_percounter_lane<Empty, early>(control, block_idx, core_type, lifecycle, binding, cfg);
#endif
        // Normal completion already retired all work and trailing barriers on
        // this lane; derive the EXIT word directly from START to avoid a
        // trailing SoC SRAM poll round-trip.
        exit_signal = launch_signal | AICORE_LIFECYCLE_EXIT_BIT;
    }
    OUT_OF_ORDER_STORE_BARRIER();
    if (admission == PercounterAdmission::Start) {
        if (work_window.start_cycle != 0 || work_window.end_cycle != 0) {
            handshake->work_start_cycle = work_window.start_cycle;
            handshake->work_end_cycle = work_window.end_cycle;
        }
    }
    // Self-clear startup handshake markers alongside the final retired_lifecycle
    // writeback so steady-state AICPU teardown needs no dirty GM RFO on this line.
#if defined(__CCE_AICORE__)
    handshake->aicpu_ready = 0;
    handshake->aicore_done = 0;
#else
    __atomic_store_n(&handshake->aicpu_ready, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&handshake->aicore_done, 0U, __ATOMIC_RELAXED);
#endif
    OUT_OF_ORDER_STORE_BARRIER();
    percounter_store_retired_lifecycle(&handshake->retired_lifecycle, exit_signal);
    dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);
    OUT_OF_ORDER_STORE_BARRIER();
    wait_for_post_close_release(&teardown_gate->post_close_release);
}

}  // namespace
}  // namespace simpler::percounter
