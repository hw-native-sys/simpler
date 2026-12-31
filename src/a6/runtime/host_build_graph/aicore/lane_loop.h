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
 * A6 calendar executor. Each lane runs its own ranges between the runtime's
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
#include "kernel_error_record.h"
#include "dispatch_payload.h"
#include "runtime.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/wire_types.h"
#include "host_build_graph/scheduler_args_dump.h"
#include "scheduler/scheduler_args_dump_tensor.h"
#include "scheduler/scheduler_graph.h"
#include "scheduler/gm.h"
#include "scheduler/lane_error.h"
#include "scheduler/image_read.h"
#include "scheduler/ssbuf.h"
#include "scheduler/soc_sram.h"
#include "calendar_sync.h"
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
    uint64_t argument_base{0};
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
    __gm__ PercounterWindowTiming *window_records{nullptr};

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
    __gm__ volatile uint32_t *lifecycle_notify;
    __gm__ PercounterControl *control;
    bool args_dump_enabled{false};
    uint64_t pmu_reg_base{0};
    uint64_t task_count;
    uint64_t run_generation{0};
    __gm__ KernelErrorRecord *error_record;
    int32_t cluster_index;
    int32_t cluster_lane;
    uint32_t cluster_count;
    uint32_t worker_id;
    PERCOUNTER_SSBUF PercounterSsbufRegion *ssbuf;
    PERCOUNTER_SSBUF PercounterInvocationContext *lane_context;

    inline __aicore__ __gm__ uint64_t *argument_words(uint64_t reference) const {
        return reinterpret_cast<__gm__ uint64_t *>(argument_base + reference);
    }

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
        // Earlier HWTS waits have their own handoff events. The row describes only the final input check.
        cfg.profile_wait.ready = get_sys_cnt_aicore();
        cfg.profile_wait.begin = begin;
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
                auto &l2 = cfg.window_records ?
                               cfg.window_records[index].row :
                               reinterpret_cast<__gm__ PercounterL2TaskTiming *>(cfg.task_records)[index];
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

inline __aicore__ void percounter_record_handoff_interval(
    const LaneConfig &cfg, PercounterTaskEventKind kind, uint64_t entry, uint64_t begin
) {
    if constexpr (task_profile_compiled) {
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

struct CalendarKernelCall {
    PercounterKernelFunc kernel;
    __gm__ int64_t *arguments;
    __gm__ TaskTimingRecord *timing_slot;
};

struct PercounterLaneBinding {
    __gm__ KernelErrorRecord *error_record;
    uint64_t group_offset;
    uint64_t generation;
    __gm__ TaskTimingRecord *task_timing_slots;
    uint64_t task_count;
    uint64_t image_bytes;
    const __gm__ CalendarRangeHeader *calendar;
    uint64_t calendar_bytes;
    uint64_t profiling_level;
    bool valid_task_count;
    bool args_dump_enabled;
};

inline __aicore__ void
percounter_warm_calendar_metadata(__gm__ PercounterControl *control, int block_idx, PercounterLaneBinding &binding) {
    const uint64_t max_bytes = calendar_capacity(control);
    if (block_idx < 0 || max_bytes < sizeof(CalendarRangeHeader)) return;
    const auto *calendar = calendar_header_at(control);
    binding.calendar = calendar;
    binding.calendar_bytes = max_bytes;
#if defined(__CCE_AICORE__)
    const uint64_t bytes = calendar->source_bytes;
    const uint32_t workers = calendar->worker_count;
    if (bytes >= sizeof(CalendarRangeHeader) && bytes <= max_bytes && static_cast<uint32_t>(block_idx) < workers &&
        calendar->lanes_offset >= sizeof(CalendarRangeHeader) && calendar->lanes_offset % alignof(CalendarLane) == 0 &&
        calendar->lanes_offset <= bytes && uint64_t{workers} * sizeof(CalendarLane) <= bytes - calendar->lanes_offset) {
        auto *preload_base = reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ CalendarRangeHeader *>(calendar));
        dc_preload(preload_base, calendar->lanes_offset + static_cast<uint32_t>(block_idx) * sizeof(CalendarLane));
    }
#endif
}

inline __aicore__ PercounterLaneBinding
percounter_prepare_lane_binding(__gm__ PercounterControl *control, int block_idx, uint32_t previous) {
    const uint64_t worker = static_cast<uint64_t>(block_idx);
    const uint64_t group_offset = control->lane_errors_offset + worker * sizeof(KernelErrorRecord);
    // Each lane samples the same lifecycle word before READY. Bias the even START by one
    // so an absent writer stays distinguishable even when START wraps to zero.
    const uint64_t generation = aicore_lifecycle_next_start(previous) + 1U;
    PercounterLaneBinding binding{};
    if (control->lane_errors_offset >= sizeof(PercounterControl) && group_offset <= control->image_bytes &&
        sizeof(KernelErrorRecord) <= control->image_bytes - group_offset) {
        binding.error_record = scheduler_state_at<KernelErrorRecord>(control, group_offset);
        binding.error_record->generation = generation;
        binding.error_record->worker = static_cast<uint32_t>(worker);
        binding.group_offset = group_offset;
    }
    binding.generation = generation;
    const uint64_t timing_offset = control->task_timing_offset;
    if (timing_offset != 0)
        binding.task_timing_slots =
            scheduler_state_at<TaskTimingRecord>(control, timing_offset) + block_idx * NUM_TASK_TIMING_SLOTS;
    binding.task_count = control->task_count;
    binding.image_bytes = control->image_bytes;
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

inline __aicore__ uint64_t percounter_launch_argument_base(const __gm__ PercounterControl &control) {
    const auto field = control.argument_base_field;
    return field ? percounter_gm_read_immutable_word(reinterpret_cast<const __gm__ void *>(field)) : 0;
}

#if defined(__CCE_AICORE__)
inline __aicore__ void percounter_prefetch_arguments(__gm__ uint64_t *args, uint64_t prefetch_word) {
    const auto prefetch = calendar_decode_argument_prefetch(prefetch_word);
#pragma clang loop unroll(disable)
    for (uint32_t offset = 0; offset < prefetch.argument_bytes; offset += CALENDAR_PREFETCH_LINE_BYTES)
        dc_preload(args, offset);

    if (prefetch.tensor_bytes == 0) return;
    // Packet descriptors need not lie within 4 GiB of the working vector.
    auto *tensors = reinterpret_cast<__gm__ uint64_t *>(
        prefetch.tensor_distance ? reinterpret_cast<uint64_t>(args) - prefetch.tensor_distance : args[0]
    );
#pragma clang loop unroll(disable)
    for (uint32_t offset = 0; offset < prefetch.tensor_bytes; offset += sizeof(simpler::hbg::Tensor))
        dc_preload(tensors, offset);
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

inline __aicore__ bool percounter_prepare_kernel_call(
    const LaneConfig &cfg, const __gm__ CalendarDispatch &dispatch, const __gm__ CalendarExecutionExtra *extra,
    uint16_t row_flags, uint64_t entry, CalendarKernelCall &call
) {
    ProfileScope scope(cfg.scalar, ProfilePhase::LoadBinding, entry);
    const uint64_t function = dispatch.kernel_entry;
    const auto reference = dispatch.args_address;
    if (function == 0 || reference == 0) {
        percounter_fail(
            cfg, SchedulerGraphResult::INVALID_CALLABLE, dispatch.profile_task_id, row_flags & CALENDAR_EXEC_ROLE_MASK
        );
        return false;
    }
#if defined(__CCE_AICORE__)
    constexpr uint16_t synchronized = CALENDAR_EXEC_SYNC_START | CALENDAR_EXEC_BARRIER_RECEIVE;
    if ((row_flags & synchronized) != 0) {
        // Fetch the 2 KiB instruction window containing the resolved entry
        // while this lane is still preparing its arguments and waiting for inputs.
        percounter_preload_calendar_entry(function);
    }
#endif
    auto *args = cfg.argument_words(reference);
#if defined(__CCE_AICORE__)
    percounter_prefetch_arguments(args, dispatch.prefetch_word);
#endif
    call.kernel = reinterpret_cast<PercounterKernelFunc>(function);
    call.arguments = reinterpret_cast<__gm__ int64_t *>(args);
    if (__builtin_expect(cfg.task_timing_slots != nullptr, false)) {
        const int32_t timing_slot = extra->timing_slot;
        if (timing_slot >= 0 && timing_slot < NUM_TASK_TIMING_SLOTS)
            call.timing_slot = cfg.task_timing_slots + timing_slot;
    }
    return true;
}

// A failed producer can strand another lane at a dependency wait. Publish
// its diagnostic before the error, without requiring the other lane to retire.
static inline __attribute__((noinline, cold)) __aicore__ void
percounter_fail_kernel(const LaneConfig &cfg, const __gm__ CalendarDispatch &dispatch, uint32_t error) {
    percounter_publish_lane_error(
        cfg.control, static_cast<SchedulerGraphResult>(error), dispatch.profile_task_id, cfg.error_record->worker,
        [&]() __aicore__ {
            auto &out = cfg.control->kernel_failure;
            const auto &detail = cfg.error_record->detail;
            out.task = dispatch.profile_task_id;
            out.func = static_cast<int32_t>(dispatch.kernel_id);
            out.block = cfg.lane_context->local.block_idx;
            out.arg_index = detail.arg_index;
            out.value = detail.arg_index < 0 ? 0 : detail.value;
            out.lower = detail.arg_index < 0 ? 0 : detail.lower;
            out.upper = detail.arg_index < 0 ? 0 : detail.upper;
            out.code = static_cast<int32_t>(error);
            dcci(reinterpret_cast<__gm__ uint8_t *>(&out), SINGLE_CACHE_LINE, CACHELINE_OUT);
            percounter_memory_barrier();
        }
    );
}

template <typename OnReturn>
inline __aicore__ bool percounter_run_task(
    const LaneConfig &cfg, const CalendarKernelCall &call, const __gm__ CalendarDispatch &dispatch, uint64_t entry,
    __gm__ CalendarTiming *calendar_timing, bool inputs_ordered, OnReturn &&on_return
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::ExecuteLane, entry);
    const bool profile = cfg.profile != nullptr || cfg.profile_buffer != nullptr;
    const uint64_t receive_time = profile ? get_sys_cnt_aicore() : 0;
    if (!inputs_ordered) percounter_memory_barrier();
    __gm__ ChipSwimlaneAicoreTaskRecord *record = nullptr;
    if (cfg.profile != nullptr) {
        record = chip_swimlane_aicore_wait_task_record(cfg.profile_head, cfg.profile);
        if (record == nullptr) {
            percounter_fail(cfg, SchedulerGraphResult::TIMEOUT);
            return false;
        }
    }
    auto *slot = call.timing_slot;
    const uint64_t start_time = get_sys_cnt_aicore();
    if (cfg.work_window.start_cycle == 0) cfg.work_window.start_cycle = start_time;
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) ++cfg.scalar->depth;
    }
    init_incore_registers();
    call.kernel(call.arguments);
    const uint64_t kernel_end = profile || slot != nullptr ? get_sys_cnt_aicore() : 0;
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) --cfg.scalar->depth;
    }
    // Finish writing kernel outputs before any completion can be published.
    {
        ProfileScope fence_scope(cfg.scalar, ProfilePhase::OutputFence, entry);
        OUT_OF_ORDER_STORE_BARRIER();
    }
    const uint64_t end_time = get_sys_cnt_aicore();
    cfg.work_window.end_cycle = end_time;
    // Never publish completion for a kernel that reported a device error.
    const auto error = percounter_ssbuf_load_field(&cfg.lane_context->kernel_error);
    if (__builtin_expect(error != 0, false)) {
        // The stream count must cover only successfully written records.
        if (record != nullptr) --cfg.profile->slot_within_buf;
        percounter_fail_kernel(cfg, dispatch, error);
        return false;
    }
    on_return();
    if (slot != nullptr && kernel_end > start_time) {
        if (start_time < slot->dispatch_cycle) slot->dispatch_cycle = start_time;
        if (kernel_end > slot->finish_cycle) slot->finish_cycle = kernel_end;
    }
    if (calendar_timing != nullptr) {
        calendar_timing->start = start_time;
        calendar_timing->end = end_time;
    }
    if (profile) {
        cfg.pending_task.kernel_end = kernel_end;
        cfg.pending_task.entry = entry;
        cfg.pending_task.finish = end_time;
        cfg.pending_task.dispatch = receive_time;
        cfg.pending_task.start = start_time;
        const TaskId token = TaskId::make_global(static_cast<int32_t>(dispatch.profile_task_id));
        TaskId::assign(cfg.pending_task.task_token, token);
        cfg.pending_stream_record = record;
        cfg.pending_task_valid = true;
    }
    return true;
}

inline __aicore__ void percounter_record_completion(
    const LaneConfig &cfg, uint64_t entry, bool control, bool credited, bool at_kernel_return
) {
    if constexpr (task_profile_compiled) {
        const uint64_t issued = percounter_task_event_clock(cfg);
        if (cfg.profile_level == 2) {
            if (!control) {
                cfg.profile_completion_event = (issued << 2) | (uint64_t{at_kernel_return} << 1) | uint64_t{credited};
                return;
            }
            // Control rows have no kernel interval to carry their input wait.
            if (cfg.profile_wait.detail != 0) {
                if (auto *event = percounter_record_task_event(
                        cfg, PercounterTaskEventKind::SkippedRowWait, entry, cfg.profile_wait.begin,
                        cfg.profile_wait.ready
                    ))
                    event->wait_detail = cfg.profile_wait.detail;
            }
        }
        percounter_record_task_event(cfg, PercounterTaskEventKind::CompletionIssue, entry, issued, credited);
    }
}

inline __aicore__ void percounter_clear_mix_signal() {
    auto *region = percounter_ssbuf_region(platform_ssbuf_hardware_base_address());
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

// Bind the lane context after the AICPU has published the cluster topology.
inline __aicore__ void percounter_prepare_lane_context(
    LaneConfig &cfg, __gm__ PercounterControl *control, int block_idx, const PercounterLaneBinding &binding,
    SchedulerClusterCoordinate coordinate, uint32_t cluster_count
) {
    cfg.control = control;
    cfg.task_timing_slots = binding.task_timing_slots;
    cfg.task_count = binding.task_count;
    cfg.run_generation = binding.generation;
    cfg.error_record = binding.error_record;
    cfg.cluster_index = coordinate.cluster_index;
    cfg.cluster_lane = coordinate.cluster_lane;
    cfg.cluster_count = cluster_count;
    cfg.worker_id = static_cast<uint32_t>(block_idx);
    // Lane setup precedes the first calendar range.
    dsb((mem_dsb_t)0);
    cfg.bind_ssbuf(percounter_ssbuf_region(platform_ssbuf_hardware_base_address()));
    auto *context = cfg.lane_context;
    context->global.sub_block_id = 0;
    context->global.async_present = 0;
    context->global.async_image_address = reinterpret_cast<uint64_t>(control);
    context->global.async_image_bytes = binding.image_bytes;
    context->global.async_generation = binding.generation;
    context->global.async_group_offset = binding.group_offset;
    context->global.async_group_index = static_cast<uint32_t>(block_idx);
    context->global.async_output_capture_refused = 0;
    percounter_ssbuf_store_field(&context->kernel_error, uint32_t{0});
    cfg.args_dump_enabled = binding.args_dump_enabled;
    if (SIMPLER_GET_DFX_FLAG(get_aicore_profiling_flag(), SIMPLER_DFX_FLAG_PMU))
        cfg.pmu_reg_base = get_aicore_pmu_reg_base();
}

template <bool Empty>
inline __aicore__ AicoreWorkWindow run_percounter_lane(
    __gm__ PercounterControl *control, int block_idx, CoreType core_type, __gm__ volatile uint32_t *lifecycle_notify,
    const PercounterLaneBinding &binding, LaneConfig &cfg, CalendarCallWindow &window
) {
    // Host-built configuration is already cached, and AICPU's topology sector at
    // the tail of PercounterControl is untouched before START; use cached loads here.
    const bool is_aic = core_type == CoreType::AIC;
    SchedulerClusterCoordinate coordinate{-1, -1};
    const uint64_t cluster_count = control->cluster_count;
    const bool valid =
        scheduler_cluster_coordinate_from_worker(block_idx, is_aic, static_cast<int32_t>(cluster_count), &coordinate);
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
    percounter_prepare_lane_context(cfg, control, block_idx, binding, coordinate, cluster_count);
    if (!binding.valid_task_count || !binding.error_record) {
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
    percounter_calendar_loop(cfg, binding.calendar, binding.calendar_bytes, window);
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

struct PercounterAdmissionClock {
    static inline __aicore__ uint64_t now() { return get_sys_cnt_aicore(); }
};

template <typename Clock = PercounterAdmissionClock>
inline __aicore__ PercounterAdmission percounter_wait_for_admission(
    __gm__ PercounterControl *control, int block_idx, __gm__ uint32_t *request, __gm__ volatile uint32_t &lifecycle,
    uint32_t previous, uint32_t *start_word = nullptr, const PERCOUNTER_SSBUF volatile uint32_t *inbox = nullptr,
    uint32_t *exit_signal_out = nullptr
) {
    // A worker that first samples the already-published EXIT has no later
    // transition to wait for. The launch-cleared slot disambiguates a retained EXIT.
    if (request != nullptr && percounter_ack_rejected_exit(*request, previous)) return PercounterAdmission::Rejected;
    const uint64_t timeout_cycles = control ? percounter_gm_read(control->scheduler_timeout_cycles) : 0;
    const uint64_t ready_wait_start = Clock::now();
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
            scheduler_watchdog_expired(ready_wait_start, Clock::now(), timeout_cycles)) {
            percounter_gm_compare_exchange(
                control->lane_error, uint64_t{0}, static_cast<uint64_t>(SchedulerGraphResult::TIMEOUT)
            );
            timed_out = true;
        }
        const uint64_t poll_start = Clock::now();
        do {
            SPIN_WAIT_HINT();
        } while (Clock::now() - poll_start < poll_cycles);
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
        if (core_type == CoreType::AIV && vector_rank >= 0 && percounter_gm_read(control->requires_mix_init) != 0)
            percounter_clear_mix_signal();
    }

#if defined(__DAV_VEC__)
    // Clear each AIV's mailbox before the report that permits publication of START.
    auto *inbox = &percounter_ssbuf_region(platform_ssbuf_hardware_base_address())->start;
    percounter_ssbuf_store_field(inbox, previous);
    percounter_memory_barrier();
#else
    constexpr auto inbox = nullptr;
#endif
    handshake->work_start_cycle = 0;
    handshake->work_end_cycle = 0;
    handshake->aicpu_ready = 0;
    // Calendar binds its control through the bootstrap, leaving the task word for the protocol report.
    handshake->task = SCHEDULER_CALENDAR_BOOTSTRAP_PROTOCOL;
    handshake->physical_core_id = get_physical_core_id();
    handshake->core_type = core_type;
    percounter_store_retired_lifecycle(&handshake->retired_lifecycle, 0);
    publish_aicore_ready(&handshake->aicore_done, block_idx + 1);
    dcci(handshake, SINGLE_CACHE_LINE, CACHELINE_OUT);
    dsb((mem_dsb_t)0);

    LaneConfig cfg{};
    CalendarCallWindow window;
    uint32_t launch_signal = 0;
    PercounterLaneBinding binding{};
    if (valid_control) {
        percounter_observe_data_cache(reinterpret_cast<__gm__ void *>(control));
        if constexpr (!Empty) {
            binding = percounter_prepare_lane_binding(control, block_idx, previous);
#if defined(__CCE_AICORE__)
            if (!control->graph_invocation_count) percounter_stage_launch_window(cfg, binding, block_idx, window);
#endif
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
        percounter_ssbuf_store_field(&cluster->start, launch_signal);
#endif
        write_reg(RegId::IPC4, AICORE_IDLE_VALUE);
        // Even an idle lane validates the current control topology before retirement.
        if constexpr (!Empty) {
            cfg.argument_base = percounter_launch_argument_base(*control);
        }
        if (!calendar_sync::start(control, block_idx, *lifecycle)) {
            work_window = {};
            percounter_publish_lane_error(control, SchedulerGraphResult::INVALID_ARGUMENTS);
        } else {
            work_window = run_percounter_lane<Empty>(control, block_idx, core_type, lifecycle, binding, cfg, window);
        }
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
    wait_for_post_close_release(&teardown_gate->post_close_release, exit_signal);
}

}  // namespace
}  // namespace simpler::percounter
