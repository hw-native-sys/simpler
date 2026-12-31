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

template <typename T>
inline __aicore__ const __gm__ T *
percounter_calendar_table(const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint64_t count) {
    if (offset < sizeof(CalendarRangeHeader) || offset % alignof(T) != 0 || offset > bytes ||
        count > (bytes - offset) / sizeof(T))
        return nullptr;
    return reinterpret_cast<const __gm__ T *>(image + offset);
}

// A failed producer cannot publish DONE. AICPU must keep the launch packet
// alive until its readers retire, so a blocked peer must observe EXIT even
// before the operator watchdog fires. Keep short waits off the lifecycle word.
inline constexpr uint32_t CALENDAR_EXIT_POLL_INTERVAL = 256;

template <typename Ready>
inline __aicore__ bool percounter_calendar_wait(const LaneConfig &cfg, Ready ready) {
    uint32_t pending = 0;
    while (!ready()) {
        ++pending;
        if (__builtin_expect(pending % CALENDAR_EXIT_POLL_INTERVAL == 0, false) &&
            (percounter_soc_sram_read(*cfg.lifecycle_notify) & AICORE_LIFECYCLE_EXIT_BIT)) {
            if constexpr (profile_compiled) {
                if (cfg.scalar != nullptr) cfg.scalar->poll_loops += pending;
            }
            return false;
        }
        SPIN_WAIT_HINT();
    }
    if constexpr (profile_compiled) {
        if (cfg.scalar != nullptr) cfg.scalar->poll_loops += pending;
    }
    return true;
}

inline __aicore__ bool percounter_calendar_wait_list(
    const LaneConfig &cfg, const __gm__ CalendarWait *waits, uint32_t count, uint64_t entry = 0, bool row_wait = false,
    bool range_exit = false
) {
    ProfileScope profile_scope(cfg.scalar, ProfilePhase::Fanin, entry);
    const uint64_t wait_begin = row_wait && count != 0 ? percounter_l2_clock() : 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t command = waits[i].read_cmd;
        const uint64_t target = waits[i].target;
        if (!calendar_sync::wait_group(cfg.control, command, target, range_exit)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, -1, target);
            return false;
        }
        if (row_wait && i + 1 == count) percounter_confirm_l2_wait(cfg, wait_begin, PercounterWaitSource::HscbGroup);
    }
    return true;
}

static __attribute__((noinline)) __aicore__ bool percounter_calendar_wait_nonempty_exit(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t boundary
) {
    const auto *waits = percounter_calendar_table<CalendarWait>(image, bytes, offset, count);
    if (waits == nullptr) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return false;
    }
    const uint64_t begin = percounter_task_event_clock(cfg);
    if (!percounter_calendar_wait_list(cfg, waits, count, 0, false, true)) return false;
    percounter_memory_barrier();
    if constexpr (task_profile_compiled) {
        if (begin != 0) {
            const uint64_t end = percounter_task_event_clock(cfg);
            if (end - begin >= PLATFORM_PROF_SYS_CNT_FREQ / 1000000)
                percounter_record_task_event(cfg, PercounterTaskEventKind::CalendarExitWait, boundary, begin, end);
        }
    }
    return true;
}

inline __aicore__ bool percounter_calendar_wait_exit(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, uint32_t offset, uint32_t count,
    uint32_t boundary = 0
) {
    return count == 0 || percounter_calendar_wait_nonempty_exit(cfg, image, bytes, offset, count, boundary);
}

inline __aicore__ bool percounter_calendar_enter(
    const LaneConfig &cfg, const __gm__ CalendarLocalJoin *join, const __gm__ CalendarWait *waits, uint32_t wait_count,
    uint32_t sequence_base, uint32_t row_ordinal, uint32_t leader_flags, uint32_t compact_join, uint64_t entry,
    bool &inputs_ordered
) {
    const auto record_inputs_ready = [&]() __aicore__ {
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::InputsReady, entry, percounter_detail_event_clock(cfg)
        );
    };
    const auto enter = [&]() __aicore__ {
        if (wait_count == 0) {
            if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) == 0) record_inputs_ready();
            return true;
        }
        if (!percounter_calendar_wait_list(cfg, waits, wait_count, entry, true)) {
            return false;
        }
        record_inputs_ready();
        return true;
    };
    if (join == nullptr && !compact_join) {
        return enter();
    }

    ProfileScope mix_scope(cfg.scalar, ProfilePhase::MixRendezvous, entry);
#if defined(__DAV_CUBE__)
    constexpr uint32_t lane = 0;
#else
    constexpr uint32_t lane = 1;
#endif
    constexpr uint32_t peer = 1 - lane;
    auto *signal = &cfg.ssbuf->mix;
    // Tokens are per-lane ordinals across phases. A newer token also
    // satisfies an observer still polling an older arrival or release.
    const uint32_t lead = leader_flags & CALENDAR_JOIN_LANE_MASK;
    if (lead != lane) {
        const uint32_t release =
            sequence_base + (compact_join ? compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT : join->arrive[lead]);
        const uint64_t begin = percounter_l2_clock();
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                return percounter_ssbuf_load_field(&signal->release[lead]) >= release;
            }))
            return false;
        percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::MixRelease);
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::MixReleaseObserved, entry, percounter_detail_event_clock(cfg)
        );
        return true;
    }
    const uint32_t release = sequence_base + (compact_join ? row_ordinal : join->arrive[lane]);
    const auto wait_local = [&]() __aicore__ {
        if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) != 0) return true;
        const uint32_t ordinal = compact_join ? (compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT) : join->arrive[peer];
        if (ordinal == 0) return true;
        const uint32_t token = sequence_base + ordinal;
        const uint64_t begin = percounter_l2_begin(cfg);
        const bool arrived = percounter_calendar_wait(cfg, [&]() __aicore__ {
            return percounter_ssbuf_load_field(&signal->arrive[peer]) >= token;
        });
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (begin != 0 && arrived) {
                if (auto *event = percounter_record_task_event(
                        cfg, PercounterTaskEventKind::HandoffMixArrival, entry, begin, percounter_l2_clock()
                    )) {
                    event->wait_detail = 1U << peer;
                }
            }
        }
        return arrived;
    };
    if (!wait_local() || !enter()) return false;
    // The fence before the release also orders this lane's input observation.
    percounter_ssbuf_store_release(&signal->release[lane], release);
    inputs_ordered = true;
    return true;
}

// Mode 0 synchronizes same-type cores. Mode 2 relays between pure and MIX waves.
// An A6 MIX cluster has one Vector peer for each Cube.
inline constexpr uint16_t CALENDAR_VECTOR_HANDOFF = 5;
inline constexpr uint16_t CALENDAR_VECTOR_TO_CUBE = 6;
inline constexpr uint16_t CALENDAR_CUBE_TO_VECTOR = 7;
inline constexpr uint16_t CALENDAR_CUBE_BARRIER = 8;
inline constexpr uint16_t CALENDAR_VECTOR_BARRIER = 9;
inline constexpr uint16_t CALENDAR_CUBE_HANDOFF = 10;
inline constexpr uint16_t CALENDAR_SAME_TYPE_MODE = 0x01;
inline constexpr uint16_t CALENDAR_CLUSTER_PEERS_MODE = 0x21;

inline __aicore__ void percounter_signal_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) return;
    if (kind == CalendarBarrierKind::Mix) {
        wait_intra_block(PIPE_MTE1, CALENDAR_VECTOR_TO_CUBE);
        ffts_cross_core_sync(PIPE_MTE1, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
        wait_flag_dev(PIPE_MTE1, CALENDAR_CUBE_BARRIER);
        set_intra_block(PIPE_MTE1, CALENDAR_CUBE_TO_VECTOR);
        set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) return;
    if (kind == CalendarBarrierKind::Mix) set_intra_block(PIPE_S, CALENDAR_VECTOR_TO_CUBE);
    else ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_BARRIER << 8) | CALENDAR_SAME_TYPE_MODE);
#endif
#else
    (void)kind;
#endif
}

inline __aicore__ void percounter_wait_calendar_barrier(CalendarBarrierKind kind) {
#if defined(__CCE_AICORE__)
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::VectorToMix) {
        wait_flag_dev(PIPE_S, CALENDAR_VECTOR_HANDOFF);
        return;
    }
    if (kind == CalendarBarrierKind::Mix) {
        wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        return;
    }
    wait_flag_dev(PIPE_S, CALENDAR_CUBE_BARRIER);
    if (kind == CalendarBarrierKind::CubeToMix)
        ffts_cross_core_sync(PIPE_FIX, (CALENDAR_CUBE_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
#else
    if (kind == CalendarBarrierKind::CubeToMix) {
        wait_flag_dev(PIPE_S, CALENDAR_CUBE_HANDOFF);
    } else if (kind == CalendarBarrierKind::Mix) {
        wait_intra_block(PIPE_S, CALENDAR_CUBE_TO_VECTOR);
    } else {
        wait_flag_dev(PIPE_S, CALENDAR_VECTOR_BARRIER);
        if (kind == CalendarBarrierKind::VectorToMix)
            ffts_cross_core_sync(PIPE_MTE3, (CALENDAR_VECTOR_HANDOFF << 8) | CALENDAR_CLUSTER_PEERS_MODE);
    }
#endif
#else
    (void)kind;
#endif
}

inline __aicore__ CalendarBarrierKind percounter_calendar_prefix(uint32_t tag, bool cube) {
    return !cube && (tag & CALENDAR_VECTOR_PREFIX) ? CalendarBarrierKind::Vector : CalendarBarrierKind::Mix;
}

inline __aicore__ void percounter_publish_barrier_progress(
    const LaneConfig &cfg, CalendarBarrierKind kind, uint32_t slot, uint32_t sequence, uint32_t actions
) {
#if defined(__DAV_CUBE__)
    if (kind == CalendarBarrierKind::Cube && slot == CALENDAR_RELAY_EXIT_SLOT)
        percounter_ssbuf_store_release(&cfg.ssbuf->cube_exit, sequence);
#else
    if (kind != CalendarBarrierKind::Vector) return;
    percounter_ssbuf_store_release(&cfg.ssbuf->vector_progress[slot], sequence);
#if defined(__CCE_AICORE__)
    // Publish the input ordinal first. A participating Cube may still
    // be waiting for it before it can produce the cluster's return.
    if (actions & CALENDAR_ROW_COLLECT) {
        if (actions & CALENDAR_ROW_LOCAL_CUBE) wait_intra_block(PIPE_MTE3, CALENDAR_CUBE_TO_VECTOR);
        percounter_signal_calendar_barrier(CalendarBarrierKind::Vector);
        percounter_wait_calendar_barrier(CalendarBarrierKind::Vector);
    }
#endif
#endif
}

inline __aicore__ void percounter_advance_calendar_barrier(
    const LaneConfig &cfg, CalendarBarrierKind kind, uint32_t slot, uint32_t ordinal, uint32_t actions, uint64_t entry,
    bool preissued, bool sole_input
) {
    const uint64_t begin = percounter_task_event_clock(cfg);
    if (!preissued) percounter_signal_calendar_barrier(kind);
    percounter_wait_calendar_barrier(kind);
    percounter_publish_barrier_progress(cfg, kind, slot, ordinal, actions);
    // Only L2 can reconstruct a sole HWTS wait from the compact task record.
    // L3/L4 and rows with multiple checks need explicit intervals.
    if (sole_input && cfg.profile_level == 2) {
        percounter_confirm_l2_wait(
            cfg, begin,
            preissued ? PercounterWaitSource::WaitCalendarBarrier : PercounterWaitSource::AdvanceCalendarBarrier
        );
    } else {
        percounter_confirm_l2_wait(cfg, begin, PercounterWaitSource::HardwareBarrier);
        percounter_record_handoff_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin);
    }
}

inline __aicore__ bool
percounter_calendar_follow(const LaneConfig &cfg, uint32_t token, uint32_t sequence_base, bool cube) {
    const uint32_t slot = token >> CALENDAR_RELAY_SLOT_SHIFT;
    const uint32_t position = token & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1);
    if (slot > CALENDAR_RELAY_EXIT_SLOT || (!cube && slot != CALENDAR_RELAY_EXIT_SLOT) || !position) return false;
    const auto *progress = cube ? &cfg.ssbuf->vector_progress[slot] : &cfg.ssbuf->cube_exit;
    const uint64_t begin = percounter_l2_begin(cfg);
    if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
            return percounter_ssbuf_load_field(progress) >= sequence_base + position;
        }))
        return false;
    percounter_confirm_l2_wait(
        cfg, begin, cube ? PercounterWaitSource::VectorProgress : PercounterWaitSource::CubeProgress
    );
    return true;
}

static __attribute__((noinline)) __aicore__ bool percounter_calendar_predicate(
    const LaneConfig &cfg, const __gm__ CalendarExecutionExtra &extra, SchedulerPredicateResult &result
) {
    const auto evaluate = [&]() __aicore__ {
        const auto reference = percounter_gm_read_immutable_word(&extra.predicate_address);
        if (reference == 0) return SchedulerPredicateResult::MALFORMED;
        return scheduler_evaluate_task_predicate(
            reinterpret_cast<__gm__ SchedulerDispatchPredicate *>(cfg.argument_base + reference)
        );
    };
    if (!extra.shared_predicate) {
        result = evaluate();
        return true;
    }
    constexpr uint64_t verdict_bits = 2;
    constexpr uint64_t verdict_mask = (uint64_t{1} << verdict_bits) - 1;
    static_assert(
        static_cast<uint64_t>(SchedulerPredicateResult::PASS) == 0 &&
        static_cast<uint64_t>(SchedulerPredicateResult::FAIL) == 1 &&
        static_cast<uint64_t>(SchedulerPredicateResult::MALFORMED) == 2 &&
        static_cast<uint64_t>(SchedulerPredicateResult::MALFORMED) + 1 == verdict_mask
    );
    static_assert(
        ((uint64_t{AICORE_LIFECYCLE_GENERATION_MASK} + 1U) << verdict_bits) >> verdict_bits ==
        uint64_t{AICORE_LIFECYCLE_GENERATION_MASK} + 1U
    );
    if (extra.task_id >= cfg.task_count || cfg.run_generation == 0 ||
        cfg.run_generation > (UINT64_MAX >> verdict_bits)) {
        result = SchedulerPredicateResult::MALFORMED;
        return true;
    }

    // Each launch derives a nonzero run_generation from its START lifecycle word
    // (wrapping across the 31-bit START range), while zeroed counter uploads start at 0.
    // Comparing generation prefixes by inequality refreshes stale verdicts across both
    // ordinary rebinds and captured image replays without relying on monotonicity.
    const uint64_t claim = cfg.run_generation << verdict_bits;
    auto *counters = reinterpret_cast<__gm__ PercounterCounter *>(
        reinterpret_cast<__gm__ uint8_t *>(cfg.control) + cfg.control->counters_offset
    );
    auto &slot = counters[extra.task_id].calendar_predicate_decision;
    uint64_t observed = percounter_gm_read(slot);
    if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
            if ((observed & ~verdict_mask) != claim) {
                // Elect the first ready row. Block 0 need not be the first
                // placed row, including on a worker with more than one block.
                const uint64_t prior = percounter_gm_compare_exchange(slot, observed, claim);
                if (prior == observed) {
                    observed = claim + 1 + static_cast<uint64_t>(evaluate());
                    percounter_gm_store(slot, observed);
                } else {
                    observed = prior;
                }
            } else if (observed == claim) {
                observed = percounter_gm_read(slot);
            }
            return (observed & ~verdict_mask) == claim && (observed & verdict_mask) != 0;
        }))
        return false;
    const uint64_t encoded = observed & verdict_mask;
    result = encoded >= 1 && encoded <= verdict_mask ? static_cast<SchedulerPredicateResult>(encoded - 1) :
                                                       SchedulerPredicateResult::MALFORMED;
    return true;
}

// Binding reads only immutable dispatch fields. Argument references are
// relative to the current launch and are resolved only after START.
struct CalendarBoundCall {
    uint64_t function;
    uint64_t reference;
    uint64_t bind_begin;
    uint64_t bind_end;
};

struct CalendarCallWindow {
    CalendarBoundCall calls[CALENDAR_WINDOW_SIZE];
    uint32_t first{0};
    uint32_t count{0};
    uint32_t replica{0};
    bool startup{false};

    inline __aicore__ bool contains(uint32_t index) const { return index - first < count; }
};

// Preload the dispatch lines together, then bind only the published suffix
// of this worker's phase. Speculation never updates block IDs or emits a
// signal. A failed lookahead leaves error reporting to the owning row.
static __attribute__((noinline)) __aicore__ void percounter_bind_window(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarExecutionRow *rows,
    uint32_t remaining, uint32_t first, uint32_t count, uint64_t displacement, bool startup, CalendarCallWindow &window
) {
    window.count = 0;
    if (!count || count > CALENDAR_WINDOW_SIZE || count > remaining) return;
    for (uint32_t i = 0; i < count; ++i) {
        const auto &row = rows[i];
        if ((row.flags & (CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) ||
            (count > 1 && !percounter_window_row(row)) || (i + 1 < count && (row.flags & CALENDAR_EXEC_NEXT_SYNC_ALL)))
            return;
        const uint64_t offset = displacement + calendar_dispatch_offset(row.dispatch_and_barriers);
        if (offset > UINT32_MAX || !percounter_calendar_table<CalendarDispatch>(image, bytes, offset, 1)) return;
#if defined(__CCE_AICORE__)
        dc_preload(reinterpret_cast<__gm__ uint64_t *>(const_cast<__gm__ uint8_t *>(image) + offset), 0);
#endif
    }
    for (uint32_t i = 0; i < count; ++i) {
        auto &call = window.calls[i];
        call.bind_begin = percounter_l2_begin(cfg);
        const auto offset = displacement + calendar_dispatch_offset(rows[i].dispatch_and_barriers);
        const auto *dispatch = reinterpret_cast<const __gm__ CalendarDispatch *>(image + offset);
        call.function = dispatch->kernel_entry;
        call.reference = dispatch->args_address;
        if (!call.function || !call.reference) return;
#if defined(__CCE_AICORE__)
        if (!i || call.function != window.calls[i - 1].function) percounter_preload_calendar_entry(call.function);
        if (!startup) percounter_prefetch_arguments(cfg.argument_words(call.reference), dispatch->prefetch_word);
#endif
        call.bind_end = percounter_l2_begin(cfg);
    }
    window.first = first;
    window.count = count;
    window.startup = startup;
}

#if defined(__CCE_AICORE__)
// The replica map is published at START. Predict a local copy for a
// fully Host-bound lane and discard it if the physical mapping differs.
static __attribute__((noinline)) __aicore__ void percounter_stage_launch_window(
    const LaneConfig &cfg, const PercounterLaneBinding &binding, uint32_t worker, CalendarCallWindow &window
) {
    const auto *header = binding.calendar;
    if (!header || !binding.valid_task_count || binding.profiling_level || binding.args_dump_enabled ||
        binding.task_timing_slots || !header->barrier_count || header->graph_order_offset || header->boundary_count ||
        header->patch_offset || header->has_deferred_tasks || header->execution_bytes != header->source_bytes ||
        header->source_bytes > binding.calendar_bytes || worker >= header->worker_count)
        return;
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(header);
    const uint32_t bytes = header->source_bytes;
    const auto *lanes =
        percounter_calendar_table<CalendarLane>(image, bytes, header->lanes_offset, header->worker_count);
    const uint32_t clusters = header->worker_count / PLATFORM_CORES_PER_BLOCKDIM;
    if (!lanes || !clusters || header->worker_count > PLATFORM_MAX_CORES ||
        header->worker_count != clusters * PLATFORM_CORES_PER_BLOCKDIM)
        return;
    const auto &lane = lanes[worker];
    if (!(lane.flags & CALENDAR_LANE_PLAIN_CALLS) || lane.diagnostics_offset || !lane.dispatch_replica_stride ||
        !lane.row_count || lane.row_count > CALENDAR_WINDOW_SIZE || lane.row_count != lane.business_end)
        return;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, lane.rows_offset, lane.row_count);
    if (!rows || calendar_window_length(*rows) != lane.row_count) return;
    const uint32_t die = get_physical_core_id() / PLATFORM_CORE_IDS_PER_DIE;
    const uint32_t replica = (worker % clusters) * CALENDAR_DISPATCH_REPLICAS / clusters;
    if (die >= PLATFORM_NUM_DIES || replica / (CALENDAR_DISPATCH_REPLICAS / PLATFORM_NUM_DIES) != die) return;
    window.replica = replica;
    percounter_bind_window(
        cfg, image, bytes, rows, lane.row_count, 0, lane.row_count, uint64_t{replica} * lane.dispatch_replica_stride,
        true, window
    );
}
#endif

inline __aicore__ bool percounter_plain_lane(const LaneConfig &cfg, const __gm__ CalendarLane &lane) {
    return (lane.flags & CALENDAR_LANE_PLAIN_CALLS) && !lane.diagnostics_offset && !cfg.task_timing_slots &&
           !cfg.args_dump_enabled && !cfg.pmu_reg_base && !cfg.profile;
}

// Recorded-window capture reads the fixed-size L2 records directly. The
// standalone exporter accepts a larger stride when the entire lane fits.
inline __aicore__ bool percounter_can_write_window_l2(const LaneConfig &cfg, uint32_t rows) {
    if constexpr (!TaskProfileCompilation<>::enabled) return false;
    return cfg.profile_level == 2 && cfg.profile_buffer && cfg.task_events && cfg.task_records &&
           cfg.profile_task_count && *cfg.profile_task_count == 0 &&
           !SIMPLER_GET_DFX_FLAG(get_aicore_profiling_flag(), SIMPLER_DFX_FLAG_SWIMLANE_RECORDED_WINDOW) &&
           uint64_t{rows} * sizeof(PercounterWindowTiming) <=
               uint64_t{cfg.profile_buffer->task_capacity} * sizeof(PercounterL2TaskTiming) &&
           cfg.task_event_count + 12ULL * rows + 8 <= cfg.task_event_capacity;
}

struct CalendarSyncState {
    bool issued{false};
    uint32_t received{0};
    uint32_t graphs_entered{0};
    uint32_t graphs_visible{0};
    bool prepare_aborted{false};
    uint64_t boundary_credit{0};
    __gm__ PercounterGraphPrepare *prepare{nullptr};
};

inline __aicore__ bool
percounter_calendar_wait_graph_ready(const LaneConfig &cfg, uint32_t target_step, CalendarSyncState &boundaries) {
    if (target_step <= boundaries.graphs_visible) return true;
    auto *ready = &boundaries.prepare->cluster_ready[cfg.cluster_index].state;
    const uint64_t required = uint64_t{target_step} << PERCOUNTER_GRAPH_READY_STEP_SHIFT;
    uint64_t observed = percounter_gm_read(*ready);
    if (__builtin_expect(observed < required, false)) {
        if ((observed & PERCOUNTER_GRAPH_READY_FAILED) != 0) return false;
        if constexpr (task_profile_compiled) {
            if (cfg.task_events != nullptr && cfg.control->test_hold_ready_step == target_step &&
                percounter_gm_read(boundaries.prepare->test_hold_waiter_observed) == 0)
                percounter_gm_store<false>(boundaries.prepare->test_hold_waiter_observed, uint64_t{1});
        }
        // Abort preserves the published prefix. Every lane must still join its HWTS barriers.
        if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
                observed = percounter_gm_read(*ready);
                return observed >= required || (observed & PERCOUNTER_GRAPH_READY_FAILED) != 0;
            })) {
            // The lifecycle EXIT read can follow a stale GM sample of the final prefix.
            percounter_memory_barrier();
            observed = percounter_gm_read(*ready);
        }
        if (observed < required) return false;
    }
    // A published prefix includes lane rows, dispatch replicas, waits and argument copies.
    percounter_observe_data_cache(ready);
    boundaries.graphs_visible = static_cast<uint32_t>(observed >> PERCOUNTER_GRAPH_READY_STEP_SHIFT);
    return true;
}

inline __aicore__ void percounter_issue_boundary(const LaneConfig &cfg, CalendarSyncState &state, uint32_t boundary) {
    percounter_signal_calendar_barrier(CalendarBarrierKind::Mix);
    state.issued = true;
    if (state.boundary_credit) percounter_soc_sram_increment(state.boundary_credit);
    percounter_record_task_event(
        cfg, PercounterTaskEventKind::SyncAllIssued, boundary, percounter_task_event_clock(cfg)
    );
}

// Every lane, including idle lanes, participates in each phase boundary.
// The exit lane settles the phase's HSCB targets before issuing the MIX barrier.
static __attribute__((noinline)) __aicore__ bool percounter_calendar_boundary(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarRangeHeader &header,
    const __gm__ CalendarExecutionRow &row, CalendarSyncState &boundaries
) {
    const uint32_t boundary = ++boundaries.received;
    ProfileScope scope(cfg.scalar, ProfilePhase::BoundarySync, boundary);
    if (!boundaries.prepare || boundary > header.boundary_count || row.mix_delta != boundary ||
        !percounter_calendar_wait_exit(cfg, image, bytes, row.dispatch_and_barriers, row.wait_count, boundary))
        return false;
    if (calendar_row_is_graph_entry_sync(row.flags)) {
        if (++boundaries.graphs_entered > cfg.control->graph_invocation_count) return false;
        if (!percounter_calendar_wait_graph_ready(cfg, boundaries.graphs_entered, boundaries)) {
            boundaries.prepare_aborted = true;
            return false;
        }
    }
    if (!boundaries.issued) percounter_issue_boundary(cfg, boundaries, boundary);
    boundaries.issued = false;
    percounter_wait_calendar_barrier(CalendarBarrierKind::Mix);
    percounter_memory_barrier();
    percounter_record_task_event(
        cfg, PercounterTaskEventKind::SyncAllReceived, boundary, percounter_task_event_clock(cfg)
    );
    return true;
}

inline __aicore__ bool percounter_calendar_execute_lane(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarLane &lane,
    const __gm__ CalendarRangeHeader &header, CalendarSyncState &boundaries, CalendarCallWindow &window
) {
    const bool has_barriers = header.barrier_count != 0;
    const auto *rows = percounter_calendar_table<CalendarExecutionRow>(image, bytes, lane.rows_offset, lane.row_count);
    const auto *diagnostics =
        lane.diagnostics_offset ?
            percounter_calendar_table<CalendarRowDiagnostics>(image, bytes, lane.diagnostics_offset, lane.row_count) :
            nullptr;
    const uint64_t displacement = uint64_t{cfg.dispatch_replica} * lane.dispatch_replica_stride;
    if ((lane.row_count && !rows) || (lane.diagnostics_offset && !diagnostics) ||
        cfg.dispatch_replica >= CALENDAR_DISPATCH_REPLICAS || displacement >= bytes)
        return false;

    const bool cube = cfg.cluster_lane == 0;
    const bool prepare = percounter_plain_lane(cfg, lane) && (!cfg.profile_level || cfg.window_records);
    if (!prepare || window.replica != cfg.dispatch_replica) window.count = 0;
    const auto stage = [&](uint32_t index, uint32_t count) __aicore__ {
        if (!window.contains(index))
            percounter_bind_window(
                cfg, image, bytes, rows + index, lane.row_count - index, index, count, displacement, false, window
            );
    };
    bool preissued = false;
    bool block_prepared = false;
    uint32_t phase_begin = 0;
    uint32_t sequence_base = 0;
    for (uint32_t i = 0; i < lane.row_count; ++i) {
        const uint64_t row_begin = percounter_task_event_clock(cfg);
        const auto &row = rows[i];
        const uint16_t flags = row.flags;
        if (calendar_row_is_sync_all(flags)) {
            if (!percounter_calendar_boundary(cfg, image, bytes, header, row, boundaries)) return false;
            sequence_base = uint32_t{row.block_index} | (uint32_t{row.block_count} << 16);
            phase_begin = i + 1;
            continue;
        }
        const uint32_t row_ordinal = i - phase_begin + 1;
        const uint32_t sequence = sequence_base + row_ordinal;
        const uint32_t tagged = row.dispatch_and_barriers;
        constexpr uint16_t hwts =
            CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_COMPLETION_BARRIER | CALENDAR_EXEC_INPUT_FOLLOWER;
        const uint32_t entry_tag = tagged & CALENDAR_BARRIER_TAG_MASK;
        const uint32_t exit_tag = (tagged >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
        if ((!has_barriers && (flags & hwts)) ||
            (!has_barriers && !boundaries.prepare && (flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION)) ||
            ((flags & CALENDAR_EXEC_WINDOW) &&
             (row.wait_count ||
              (flags & (CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_CONTROL | CALENDAR_EXEC_PREDICATE)) ||
              calendar_window_length(row) > CALENDAR_WINDOW_SIZE ||
              calendar_window_length(row) > lane.row_count - i)) ||
            ((flags & CALENDAR_EXEC_BARRIER_RECEIVE) != 0) != (entry_tag != 0) ||
            ((flags & CALENDAR_EXEC_COMPLETION_BARRIER) != 0) != (exit_tag != 0))
            return false;
        const uint64_t offset = displacement + calendar_dispatch_offset(tagged);
        if (offset > UINT32_MAX) return false;
        const auto *dispatch = percounter_calendar_table<CalendarDispatch>(image, bytes, offset, 1);
        const bool barrier_only = (flags & CALENDAR_EXEC_BARRIER_ONLY_COMPLETION) != 0;
        if (!dispatch || (dispatch->done_add_cmd == 0) != barrier_only ||
            dispatch->done_add_cmd > cfg.control->completion_groups)
            return false;
        const auto *extra = percounter_calendar_table<CalendarExecutionExtra>(image, bytes, dispatch->extra_offset, 1);
        if (!extra || extra->may_defer || extra->barrier_defer_wait_count) return false;
        const uint32_t wait_count = row.wait_count;
        const auto *waits =
            wait_count ? percounter_calendar_table<CalendarWait>(image, bytes, dispatch->waits_offset, wait_count) :
                         nullptr;
        if (wait_count && !waits) return false;
        const uint64_t entry = percounter_order_entry(dispatch->profile_task_id, row.block_index, row.block_count);

        const bool control = (flags & CALENDAR_EXEC_CONTROL) != 0;
        const bool predicated = (flags & CALENDAR_EXEC_PREDICATE) != 0;
        auto *row_event = percounter_record_task_event(
            cfg, PercounterTaskEventKind::RowBegin, entry, profile_compiled ? row_begin : 0
        );
        if constexpr (TaskProfileCompilation<>::enabled) {
            if (cfg.profile_level == 2) {
                cfg.profile_row_begin = row_begin;
                cfg.profile_row_index = i;
                cfg.profile_wait = {};
                cfg.profile_completion_event = 0;
            }
        }
        auto *timing = cfg.window_records ? cfg.window_records + *cfg.profile_task_count : nullptr;
        if (timing) {
            timing->bind_begin = 0;
            timing->wait_begin = 0;
        }
        if (prepare && percounter_window_row(row) && (has_barriers || calendar_window_length(row) > 1))
            stage(i, calendar_window_length(row));
        const bool staged = window.contains(i);
        CalendarKernelCall call{};
        const auto bind_call = [&]() __aicore__ {
            if (staged) {
                const auto &bound = window.calls[i - window.first];
                call.kernel = reinterpret_cast<PercounterKernelFunc>(bound.function);
                call.arguments = reinterpret_cast<__gm__ int64_t *>(cfg.argument_words(bound.reference));
#if defined(__CCE_AICORE__)
                if (window.startup)
                    percounter_prefetch_arguments(cfg.argument_words(bound.reference), dispatch->prefetch_word);
#endif
                if (timing) {
                    timing->bind_begin = bound.bind_begin;
                    timing->bind_end = bound.bind_end;
                }
            } else {
                const auto begin = percounter_l2_begin(cfg);
                if (!percounter_prepare_kernel_call(cfg, *dispatch, extra, flags, entry, call)) return false;
                percounter_record_handoff_interval(cfg, PercounterTaskEventKind::HandoffLoadBinding, entry, begin);
            }
            if (!block_prepared) percounter_set_local_block(cfg, row.block_index, row.block_count);
            block_prepared = false;
            return true;
        };
        if (!control && !predicated && !bind_call()) return false;

        // A partial wave can mark a relay or a collective return on an
        // otherwise empty join. Compact joins use the same bits for ordinals.
        const uint32_t raw = row.mix_delta;
        const uint32_t actions = (flags & CALENDAR_ROW_AUX) ? raw & CALENDAR_ROW_ACTIONS : 0;
        const uint32_t payload = (flags & CALENDAR_EXEC_WINDOW) ? raw & UINT16_MAX : raw & ~actions;
        const uint32_t delta = (flags & CALENDAR_EXEC_ZERO_MIX_DELTA) ? 0 : payload;
        const bool follower = (flags & CALENDAR_EXEC_INPUT_FOLLOWER) != 0;
        const bool joined = delta && !follower;
        const uint32_t compact = joined && (delta & CALENDAR_JOIN_TAG) ? delta : 0;
        const auto *join =
            joined && !compact ? percounter_calendar_table<CalendarLocalJoin>(image, bytes, delta, 1) : nullptr;
        if (joined && !compact && !join) return false;
        uint32_t leader = 0;
        if (joined) {
            leader = compact ? ((compact & CALENDAR_JOIN_TAG) - 1) |
                                   ((compact & CALENDAR_JOIN_RELEASE) ? CALENDAR_JOIN_RELEASE_ONLY : 0U) :
                               join->leader_lane;
            if ((leader & CALENDAR_JOIN_LANE_MASK) >= PLATFORM_CORES_PER_BLOCKDIM) return false;
            const uint32_t local = cfg.cluster_lane;
            if (!(leader & CALENDAR_JOIN_RELEASE_ONLY) && (leader & CALENDAR_JOIN_LANE_MASK) != local)
                percounter_ssbuf_store_release(
                    &cfg.ssbuf->mix.arrive[local], sequence_base + (compact ? row_ordinal : join->arrive[local])
                );
        }
        if (entry_tag) {
            const bool prefix = (tagged & CALENDAR_MIX_PREFIX) != 0;
            if (prefix) {
                percounter_advance_calendar_barrier(
                    cfg, percounter_calendar_prefix(tagged, cube), CALENDAR_RELAY_PREFIX_SLOT, sequence, actions, entry,
                    preissued, false
                );
            }
            percounter_advance_calendar_barrier(
                cfg, calendar_decode_barrier(entry_tag, cube, true), CALENDAR_RELAY_ENTRY_SLOT, sequence, actions,
                entry, preissued && !prefix, !prefix && !control && !joined && !follower && !wait_count
            );
            preissued = false;
        }
        bool inputs_ordered = false;
        if (follower) {
            if (wait_count || !percounter_calendar_follow(cfg, delta, sequence_base, cube)) return false;
        } else if ((joined || wait_count) &&
                   !percounter_calendar_enter(
                       cfg, join, waits, wait_count, sequence_base, row_ordinal, leader, compact, entry, inputs_ordered
                   )) {
            return false;
        }
        if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();

        bool skip = control;
        if (predicated) {
            SchedulerPredicateResult verdict{};
            if (!control && !percounter_calendar_predicate(cfg, *extra, verdict)) return false;
            if (control || verdict == SchedulerPredicateResult::MALFORMED) {
                percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
                return false;
            }
            skip = verdict == SchedulerPredicateResult::FAIL;
            if (!skip && !bind_call()) return false;
            inputs_ordered = false;
        }
        const bool capture = cfg.args_dump_enabled && !control;
        if (capture && !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::BEFORE_DISPATCH)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
            return false;
        }
        __gm__ CalendarTiming *sample = nullptr;
        if (diagnostics && diagnostics[i].sample_offset) {
            sample = const_cast<__gm__ CalendarTiming *>(
                percounter_calendar_table<CalendarTiming>(image, bytes, diagnostics[i].sample_offset, 1)
            );
            if (!sample) return false;
        }
        const auto publish_completion = [&](bool at_kernel_return) __aicore__ {
            ProfileScope profile_scope(cfg.scalar, ProfilePhase::Complete, entry);
            calendar_sync::publish(dispatch->done_add_cmd);
#if defined(__CCE_AICORE__) && defined(__DAV_CUBE__)
            if (follower && (actions & CALENDAR_ROW_COLLECT)) set_intra_block(PIPE_FIX, CALENDAR_CUBE_TO_VECTOR);
#endif
            percounter_record_completion(cfg, entry, skip, !barrier_only, at_kernel_return);
        };
        const auto exit_kind = calendar_decode_barrier(exit_tag, cube, false);
        bool completion_signaled = false;
        const auto signal_exit = [&]() __aicore__ {
            // Task bookkeeping can separate the completion checkpoint from the HWTS signal.
            const uint64_t signal_begin = percounter_task_event_clock(cfg);
            percounter_signal_calendar_barrier(exit_kind);
            percounter_record_handoff_interval(cfg, PercounterTaskEventKind::HandoffSignalBarrier, entry, signal_begin);
        };
        if (skip) {
            percounter_memory_barrier();
            if (sample) {
                // A skipped row still needs a complete timing sample.
                const uint64_t cycles = get_sys_cnt_aicore();
                sample->start = cycles;
                sample->end = cycles;
            }
        } else {
            const auto on_return = [&]() __aicore__ {
                if (cfg.args_dump_enabled) return;
#if defined(__DAV_VEC__)
                // The Vector arrival is a flag. Let Cube begin the MIX
                // rendezvous while this lane issues its DONE credit.
                if (exit_kind == CalendarBarrierKind::Mix) {
                    signal_exit();
                    completion_signaled = true;
                }
#endif
                publish_completion(true);
            };
            if (!percounter_run_task(cfg, call, *dispatch, entry, sample, inputs_ordered, on_return)) return false;
        }
        if (capture && !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::AFTER_COMPLETION)) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS, extra->task_id);
            return false;
        }
        if (skip || cfg.args_dump_enabled) publish_completion(false);
        const bool successor = i + 1 < lane.row_count && !(flags & CALENDAR_EXEC_NEXT_SYNC_ALL);
        if (exit_tag) {
            if (!completion_signaled) signal_exit();
            // A cross-engine handoff must reach the receiving peer immediately.
            // For a local exit we can prepare a private call while HWTS runs.
            if (prepare && successor && calendar_can_prepare_successor(exit_kind)) {
                const auto &next = rows[i + 1];
                if (!calendar_resume_window(exit_kind, cube, next)) {
                    stage(i + 1, 1);
                    if (exit_kind == CalendarBarrierKind::Mix && window.contains(i + 1) &&
                        calendar_can_delay_mix_wait(next.flags, next.wait_count)) {
                        percounter_set_local_block(cfg, next.block_index, next.block_count);
                        block_prepared = true;
                    }
                }
            }
            const uint64_t wait_begin = percounter_task_event_clock(cfg);
            percounter_wait_calendar_barrier(exit_kind);
            percounter_publish_barrier_progress(cfg, exit_kind, CALENDAR_RELAY_EXIT_SLOT, sequence, actions);
            if (timing && staged) {
                timing->wait_begin = wait_begin;
                timing->wait_end = percounter_l2_clock();
            } else {
                percounter_record_handoff_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, wait_begin);
            }
        }
        if (prepare && (flags & CALENDAR_EXEC_NEXT_SYNC_ALL) && i + 1 < lane.row_count) {
            const auto &sync = rows[i + 1];
            // A Graph entry belongs to the next publication. Only an ordinary
            // boundary with no outstanding exit targets can be issued early.
            if (calendar_row_is_sync_all(sync.flags) && !calendar_row_is_graph_entry_sync(sync.flags) &&
                !sync.wait_count && boundaries.received < header.boundary_count &&
                sync.mix_delta == boundaries.received + 1) {
                percounter_issue_boundary(cfg, boundaries, boundaries.received + 1);
                if (!(sync.flags & CALENDAR_EXEC_NEXT_SYNC_ALL) && i + 2 < lane.row_count &&
                    (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR))
                    stage(i + 2, 1);
            }
        }
        // A prefix is the first generation and must be consumed before its entry.
        if (successor && !cfg.task_timing_slots && !cfg.args_dump_enabled) {
            const auto &next = rows[i + 1];
            if (has_barriers && (next.flags & CALENDAR_EXEC_BARRIER_RECEIVE)) {
                const uint32_t tagged_next = next.dispatch_and_barriers;
                const auto kind = calendar_decode_barrier(tagged_next & CALENDAR_BARRIER_TAG_MASK, cube, true);
                if (kind == CalendarBarrierKind::None) return false;
                percounter_signal_calendar_barrier(
                    (tagged_next & CALENDAR_MIX_PREFIX) ? percounter_calendar_prefix(tagged_next, cube) : kind
                );
                preissued = true;
            }
            if (prepare && (flags & CALENDAR_EXEC_PREFETCH_SUCCESSOR))
                stage(i + 1, percounter_window_row(next) ? calendar_window_length(next) : 1);
        }
        if (sample) dcci(sample, SINGLE_CACHE_LINE, CACHELINE_OUT);
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::LocalRetired, entry, percounter_detail_event_clock(cfg)
        );
        percounter_commit_task_timing(cfg);
    }
    if (boundaries.received != header.boundary_count) return false;
    if (diagnostics) percounter_memory_barrier();
    return percounter_calendar_wait_exit(cfg, image, bytes, lane.exit_wait_offset, lane.exit_wait_count);
}

inline __aicore__ void percounter_calendar_loop(
    LaneConfig &cfg, const __gm__ CalendarRangeHeader *calendar, uint64_t capacity, CalendarCallWindow &window
) {
    if (!calendar || capacity < sizeof(CalendarRangeHeader)) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    const auto *image = reinterpret_cast<const __gm__ uint8_t *>(calendar);
    const uint64_t bytes = calendar->execution_bytes;
    const uint32_t workers = calendar->worker_count;
    const auto *lanes = percounter_calendar_table<CalendarLane>(image, bytes, calendar->lanes_offset, workers);
    const uint32_t barriers = calendar->barrier_count;
    if (bytes > capacity || workers != cfg.cluster_count * PLATFORM_CORES_PER_BLOCKDIM || cfg.worker_id >= workers ||
        !lanes || calendar->has_deferred_tasks ||
        (barriers &&
         !percounter_calendar_table<CalendarBarrierKind>(image, bytes, calendar->barrier_kinds_offset, barriers))) {
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    CalendarSyncState boundaries{};
    uint64_t credit = 0;
    if (calendar->graph_order_offset != 0) {
        const uint64_t offset = cfg.control->graph_prepare_offset;
        const uint64_t limit = cfg.control->calendar_offset;
        credit = percounter_soc_sram_add_address(calendar->progress_notify);
        if (!credit || static_cast<uint32_t>(cfg.cluster_index) >= SCHEDULER_CLUSTER_CAPACITY ||
            offset < sizeof(PercounterControl) || offset % alignof(PercounterGraphPrepare) || offset > limit ||
            sizeof(PercounterGraphPrepare) > limit - offset) {
            percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
            return;
        }
        boundaries.prepare = scheduler_state_at<PercounterGraphPrepare>(cfg.control, offset);
        if (calendar->initial_graph_invocation != 0) boundaries.graphs_entered = 1;
        if (cfg.worker_id + 1 == workers) boundaries.boundary_credit = credit;
    }
    const auto &lane = lanes[cfg.worker_id];
    if (percounter_plain_lane(cfg, lane) && percounter_can_write_window_l2(cfg, lane.row_count)) {
        cfg.profile_buffer->window_l2 = 1;
        cfg.window_records = reinterpret_cast<__gm__ PercounterWindowTiming *>(cfg.task_records);
    }
    if (!percounter_calendar_execute_lane(cfg, image, bytes, lane, *calendar, boundaries, window)) {
        if (!boundaries.prepare_aborted) percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
        return;
    }
    // A single Graph with no phase boundaries still owes one retirement credit per lane.
    if (credit) {
        percounter_memory_barrier();
        percounter_soc_sram_increment(credit);
    }
}
