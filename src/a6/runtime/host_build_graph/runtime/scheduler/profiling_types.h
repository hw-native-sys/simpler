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
#pragma once

#include <type_traits>

#include "scheduler/scheduler_types.h"

namespace simpler::percounter {

enum class ProfilePhase : uint8_t {
    Window,
    Resolve,
    Fanin,
    LoadBinding,
    ExecuteLane,
    Complete,
    Step,
    Claim,
    Publish,
    Discover,
    SharedHead,
    SharedService,
    Entry,
    Idle,
    ReleasePublication,
    AsyncPoll,
    LaneSetup,
    AsyncSeal,
    AtomicFetchAdd,
    AtomicFetchAddIssue,
    AtomicCas,
    AtomicStoreIssue,
    BypassLoad,
    DcciOut,
    DcciSingle,
    DcciEntire,
    DsbAll,
    SsbufLoad,
    SsbufStore,
    TraceFinish,
    TraceFinishCleanEntire,
    TraceFinishBarrier,
    BypassStoreIssue,
    DsbDdr,
    BoundarySync,
    MixRendezvous,
    OutputFence,
    SocSramRead,
    SocSramAddIssue,
    SocSramOrIssue,
    SignalCalendarBarrier,
    WaitCalendarBarrier,
    AdvanceCalendarBarrier,
    WaitWaveDefer,
};

constexpr bool percounter_profile_is_soc_sram(ProfilePhase phase) {
    return phase == ProfilePhase::SocSramRead || phase == ProfilePhase::SocSramAddIssue ||
           phase == ProfilePhase::SocSramOrIssue;
}

constexpr const char *profile_phase_name(ProfilePhase kind) {
    switch (kind) {
    case ProfilePhase::Window:
        return "scalar_window";
    case ProfilePhase::Resolve:
        return "scalar_percounter_resolve";
    case ProfilePhase::Fanin:
        return "scalar_percounter_probe_fanin";
    case ProfilePhase::LoadBinding:
        return "scalar_percounter_load_calendar_binding";
    case ProfilePhase::ExecuteLane:
        return "scalar_percounter_calendar_execute_lane";
    case ProfilePhase::Complete:
        return "scalar_percounter_publish_completion";
    case ProfilePhase::Step:
        return "scalar_percounter_step";
    case ProfilePhase::Claim:
        return "scalar_percounter_claim";
    case ProfilePhase::Publish:
        return "scalar_percounter_own_entry";
    case ProfilePhase::Discover:
        return "scalar_percounter_discover_records";
    case ProfilePhase::SharedHead:
        return "scalar_percounter_shared_head";
    case ProfilePhase::SharedService:
        return "scalar_percounter_service_records";
    case ProfilePhase::Entry:
        return "scalar_percounter_entry";
    case ProfilePhase::Idle:
        return "scalar_percounter_idle";
    case ProfilePhase::ReleasePublication:
        return "scalar_percounter_release_mix_publication";
    case ProfilePhase::AsyncPoll:
        return "scalar_percounter_async_tick";
    case ProfilePhase::LaneSetup:
        return "scalar_run_percounter_lane";
    case ProfilePhase::AsyncSeal:
        return "scalar_percounter_async_seal";
    case ProfilePhase::AtomicFetchAdd:
        return "scalar_atomic_fetch_add";
    case ProfilePhase::AtomicFetchAddIssue:
        return "scalar_atomic_fetch_add_issue";
    case ProfilePhase::AtomicCas:
        return "scalar_atomic_cas";
    case ProfilePhase::AtomicStoreIssue:
        return "scalar_atomic_store_issue";
    case ProfilePhase::BypassLoad:
        return "scalar_bypass_load";
    case ProfilePhase::DcciOut:
        return "scalar_dcci_out";
    case ProfilePhase::DcciSingle:
        return "scalar_dcci_single";
    case ProfilePhase::DcciEntire:
        return "scalar_dcci_entire";
    case ProfilePhase::DsbAll:
        return "scalar_dsb_all";
    case ProfilePhase::SsbufLoad:
        return "scalar_ssbuf_load";
    case ProfilePhase::SsbufStore:
        return "scalar_ssbuf_store";
    case ProfilePhase::TraceFinish:
        return "scalar_trace_finish";
    case ProfilePhase::TraceFinishCleanEntire:
        return "scalar_trace_finish_clean_entire";
    case ProfilePhase::TraceFinishBarrier:
        return "scalar_trace_finish_barrier";
    case ProfilePhase::BypassStoreIssue:
        return "scalar_bypass_store_issue";
    case ProfilePhase::DsbDdr:
        return "scalar_dsb_ddr";
    case ProfilePhase::BoundarySync:
        return "scalar_calendar_boundary_sync";
    case ProfilePhase::MixRendezvous:
        return "scalar_calendar_mix_rendezvous";
    case ProfilePhase::OutputFence:
        return "scalar_calendar_output_fence";
    case ProfilePhase::SocSramRead:
        return "scalar_soc_sram_read";
    case ProfilePhase::SocSramAddIssue:
        return "scalar_soc_sram_add_issue";
    case ProfilePhase::SocSramOrIssue:
        return "scalar_soc_sram_or_issue";
    case ProfilePhase::SignalCalendarBarrier:
        return "scalar_percounter_signal_calendar_barrier";
    case ProfilePhase::WaitCalendarBarrier:
        return "scalar_percounter_wait_calendar_barrier";
    case ProfilePhase::AdvanceCalendarBarrier:
        return "scalar_percounter_advance_calendar_barrier";
    case ProfilePhase::WaitWaveDefer:
        return "scalar_percounter_calendar_wait_wave_defer";
    }
    return "unknown";
}

enum class PercounterWaitSource : uint32_t {
    NoDependency,
    InitialReady,
    PeriodicCounter,
    HscbGroup,
    MixRelease,
    GmWatermark,
    HardwareBarrier,
    DeferredCompletion,
    WaitCalendarBarrier,
    AdvanceCalendarBarrier,
    VectorProgress,
    CubeProgress
};
struct PercounterWaitObservation {
    uint64_t begin, ready;
    uint32_t detail;
};
static_assert(
    std::is_trivially_copyable_v<PercounterWaitObservation> && std::is_standard_layout_v<PercounterWaitObservation>
);
inline constexpr uint32_t WAIT_SOURCE_MASK = 15;
inline constexpr uint32_t WAIT_ROUNDS_SHIFT = 4;

struct PercounterTaskTiming {
    uint64_t dispatch;
    uint64_t start;
    union {
        uint64_t finish;        // L3/L4 post-fence timestamp.
        uint32_t l2_row_index;  // L2 position in the continuous lane calendar.
    };
    TaskId task_token;
    uint64_t entry;
    uint64_t kernel_end;

    // Only L3/L4 record a per-member post-fence timestamp.
    uint64_t scheduler_finish(uint32_t profiling_level) const { return profiling_level >= 3 ? finish : kernel_end; }
};

struct PercounterL2TaskTiming {
    PercounterTaskTiming timing;
    // L2 packs the local completion checkpoint and its call site with the 0/1 DONE contribution.
    // A deferred row has no immediate issue; its transition uses the async event stream.
    uint64_t completion_event;
    uint64_t l2_row_begin;
    PercounterWaitObservation wait;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline constexpr uint64_t percounter_task_record_bytes(uint32_t level) {
    return level == 2 ? sizeof(PercounterL2TaskTiming) : sizeof(PercounterTaskTiming);
}

static_assert(sizeof(PercounterTaskTiming) == 48);
static_assert(sizeof(PercounterL2TaskTiming) == 88);
static_assert(
    std::is_trivially_copyable_v<PercounterL2TaskTiming> && std::is_standard_layout_v<PercounterL2TaskTiming>
);

// Store adjacent timestamps in the same two Scalar cache lines.
// A non-window row uses the original event stream and zero bind_begin.
struct alignas(64) PercounterWindowTiming {
    PercounterL2TaskTiming row;
    uint64_t bind_begin, bind_end;
    // The completion event precedes a separate exit signal, if any.
    uint64_t signal_end, wait_begin, wait_end;
};
static_assert(sizeof(PercounterWindowTiming) == 128);
static_assert(
    std::is_trivially_copyable_v<PercounterWindowTiming> && std::is_standard_layout_v<PercounterWindowTiming>
);

enum class PercounterTaskEventKind : uint32_t {
    RowBegin,
    InputsReady,
    MixReleaseObserved,
    Ready,
    KernelEnd,
    CompletionIssue,
    LocalRetired,
    DeferRegistered,
    DeferredCompletionIssue,
    DeferPollBegin,
    DeferSignalReady,
    SkippedRowWait,
    HandoffLoadBinding,
    HandoffWaitBarrier,
    HandoffPrefetchBinding,
    HandoffSignalBarrier,
    HandoffRelayBarrier,
    HandoffSpillRow,
    HandoffMixArrival,
    SyncAllIssued,
    SyncAllReceived,
    CalendarExitWait,
    HandoffCubeProgress,
};

struct PercounterTaskEvent {
    uint64_t cycles;
    uint64_t entry;
    uint64_t detail;  // For RowBegin, the Ready timestamp or zero if the row never became ready.
    PercounterTaskEventKind kind;
    uint32_t wait_detail{0};  // Skipped-row dependency observation or MIX arrival peer-lane mask.
};

inline constexpr uint32_t PERCOUNTER_SCALAR_WORD_CAPACITY =
    SCHEDULER_SCALAR_RECORD_CAPACITY * sizeof(SchedulerScalarRecord) / sizeof(uint64_t);
inline constexpr uint64_t PERCOUNTER_SCALAR_EXTENDED = UINT64_C(1) << 63;

// One word holds a 32-bit start offset, 16-bit duration, 8-bit phase and
// 7-bit depth. Extended rows preserve the complete logical record in five words.
inline bool percounter_decode_scalar_storage(
    const uint64_t *words, uint32_t size, uint32_t &cursor, uint64_t window_start, SchedulerScalarRecord &record
) {
    if (cursor >= size) return false;
    const uint64_t head = words[cursor++];
    if ((head & PERCOUNTER_SCALAR_EXTENDED) != 0) {
        if (size - cursor < 4 || (head & ~(PERCOUNTER_SCALAR_EXTENDED | UINT64_C(0xffffffff))) != 0) return false;
        record.kind = static_cast<uint32_t>(head);
        record.start_time = words[cursor++];
        record.end_time = words[cursor++];
        record.task_ref = static_cast<int64_t>(words[cursor++]);
        const uint64_t count = words[cursor++];
        if (count > UINT32_MAX) return false;
        record.count = static_cast<uint32_t>(count);
    } else {
        const uint64_t offset = static_cast<uint32_t>(head);
        const uint64_t duration = (head >> 32) & UINT16_MAX;
        if (window_start > UINT64_MAX - offset || window_start + offset > UINT64_MAX - duration) return false;
        record.start_time = window_start + offset;
        record.end_time = record.start_time + duration;
        record.kind = static_cast<uint32_t>((head >> 48) & UINT8_MAX) | (static_cast<uint32_t>(head >> 56) << 16);
        record.task_ref = -1;
        record.count = 1;
    }
    return record.end_time >= record.start_time;
}

struct alignas(64) PercounterProfileBuffer {
    uint64_t scalar_records_offset;
    uint64_t task_records_offset;
    uint32_t task_capacity;
    uint32_t task_committed;
    uint32_t task_dropped;
    uint32_t worker_id;
    int32_t physical_core_id;
    int32_t core_type;
    int32_t cluster_index;
    int32_t cluster_lane;
    uint32_t scalar_dropped;
    uint64_t scalar_write_cycles;
    uint64_t scalar_poll_loops;
    uint64_t scalar_short_intervals;
    uint64_t scalar_function_min_cycles;
    uint64_t scalar_window_start;
    uint32_t scalar_storage_words;
    uint32_t event_capacity;
    uint32_t event_committed;
    uint32_t event_dropped;
    uint64_t event_records_offset;
    uint32_t window_l2;
};
static_assert(sizeof(PercounterProfileBuffer) == 128);
static_assert(
    std::is_trivially_copyable_v<PercounterProfileBuffer> && std::is_standard_layout_v<PercounterProfileBuffer>
);
static_assert(std::is_trivially_copyable_v<PercounterTaskTiming> && std::is_standard_layout_v<PercounterTaskTiming>);
static_assert(std::is_trivially_copyable_v<PercounterTaskEvent> && std::is_standard_layout_v<PercounterTaskEvent>);

}  // namespace simpler::percounter
