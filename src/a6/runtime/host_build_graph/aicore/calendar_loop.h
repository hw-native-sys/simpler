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
inline __aicore__ bool percounter_calendar_wait(const LaneConfig &cfg, Ready ready, const uint32_t &retry_cycles = 0) {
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
#if defined(__CCE_AICORE__)
        if (retry_cycles != 0 && pending > 2) {
            const uint64_t retry_start = get_sys_cnt_aicore();
            while (get_sys_cnt_aicore() - retry_start < retry_cycles) {}
        }
#endif
        SPIN_WAIT_HINT();
    }
    (void)retry_cycles;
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
    uint32_t row_ordinal, uint32_t leader_flags, uint32_t compact_join, uint64_t entry, bool &inputs_ordered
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
        const uint32_t release = (compact_join ? compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT : join->arrive[lead]);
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
    const uint32_t release = (compact_join ? row_ordinal : join->arrive[lane]);
    const auto wait_local = [&]() __aicore__ {
        if ((leader_flags & CALENDAR_JOIN_RELEASE_ONLY) != 0) return true;
        const uint32_t ordinal = compact_join ? (compact_join >> CALENDAR_JOIN_PAYLOAD_SHIFT) : join->arrive[peer];
        if (ordinal == 0) return true;
        const uint32_t token = ordinal;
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
        percounter_record_barrier_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, begin);
    }
}

inline __aicore__ bool percounter_calendar_follow(const LaneConfig &cfg, uint32_t token, bool cube) {
    const uint32_t slot = token >> CALENDAR_RELAY_SLOT_SHIFT;
    const uint32_t position = token & ((1U << CALENDAR_RELAY_SLOT_SHIFT) - 1);
    if (slot > CALENDAR_RELAY_EXIT_SLOT || (!cube && slot != CALENDAR_RELAY_EXIT_SLOT) || !position) return false;
    const auto *progress = cube ? &cfg.ssbuf->vector_progress[slot] : &cfg.ssbuf->cube_exit;
    const uint64_t begin = percounter_l2_begin(cfg);
    if (!percounter_calendar_wait(cfg, [&]() __aicore__ {
            return percounter_ssbuf_load_field(progress) >= position;
        }))
        return false;
    percounter_confirm_l2_wait(
        cfg, begin, cube ? PercounterWaitSource::VectorProgress : PercounterWaitSource::CubeProgress
    );
    return true;
}

inline __aicore__ bool percounter_calendar_execute_lane(
    const LaneConfig &cfg, const __gm__ uint8_t *image, uint64_t bytes, const __gm__ CalendarLane &lane,
    bool has_barriers
) {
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
    bool preissued = false;
    for (uint32_t i = 0; i < lane.row_count; ++i) {
        const uint64_t row_begin = percounter_task_event_clock(cfg);
        const auto &row = rows[i];
        const uint16_t flags = row.flags;
        const uint32_t tagged = row.dispatch_and_barriers;
        constexpr uint16_t hwts = CALENDAR_EXEC_BARRIER_RECEIVE | CALENDAR_EXEC_COMPLETION_BARRIER |
                                  CALENDAR_EXEC_INPUT_FOLLOWER | CALENDAR_EXEC_BARRIER_ONLY_COMPLETION;
        const uint32_t entry_tag = tagged & CALENDAR_BARRIER_TAG_MASK;
        const uint32_t exit_tag = (tagged >> CALENDAR_BARRIER_EXIT_SHIFT) & CALENDAR_BARRIER_TAG_MASK;
        if ((flags & (CALENDAR_EXEC_PREDICATE | CALENDAR_EXEC_WINDOW | CALENDAR_EXEC_NEXT_SYNC_ALL)) ||
            calendar_row_is_sync_all(flags) || (!has_barriers && (flags & hwts)) ||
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
        CalendarKernelCall call{};
        if (!control && !percounter_prepare_kernel_call(
                            cfg, *dispatch, extra, row.block_index, row.block_count, flags, entry, call
                        ))
            return false;

        // A partial wave can mark a relay or a collective return on an
        // otherwise empty join. Compact joins use the same bits for ordinals.
        const uint32_t raw = row.mix_delta;
        const uint32_t actions = (flags & CALENDAR_ROW_AUX) ? raw & CALENDAR_ROW_ACTIONS : 0;
        const uint32_t delta = (flags & CALENDAR_EXEC_ZERO_MIX_DELTA) ? 0 : raw & ~actions;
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
                percounter_ssbuf_store_release(&cfg.ssbuf->mix.arrive[local], compact ? i + 1 : join->arrive[local]);
        }
        if (entry_tag) {
            const bool prefix = (tagged & CALENDAR_MIX_PREFIX) != 0;
            if (prefix) {
                percounter_advance_calendar_barrier(
                    cfg, percounter_calendar_prefix(tagged, cube), CALENDAR_RELAY_PREFIX_SLOT, i + 1, actions, entry,
                    preissued, false
                );
            }
            percounter_advance_calendar_barrier(
                cfg, calendar_decode_barrier(entry_tag, cube, true), CALENDAR_RELAY_ENTRY_SLOT, i + 1, actions, entry,
                preissued && !prefix, !prefix && !control && !joined && !follower && !wait_count
            );
            preissued = false;
        }
        bool inputs_ordered = false;
        if (follower) {
            if (wait_count || !percounter_calendar_follow(cfg, delta, cube)) return false;
        } else if ((joined || wait_count) &&
                   !percounter_calendar_enter(
                       cfg, join, waits, wait_count, i + 1, leader, compact, entry, inputs_ordered
                   )) {
            return false;
        }
        if (row_event != nullptr) row_event->detail = get_sys_cnt_aicore();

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
            percounter_record_completion(cfg, entry, control, !barrier_only, at_kernel_return);
        };
        const auto exit_kind = calendar_decode_barrier(exit_tag, cube, false);
        bool completion_signaled = false;
        const auto signal_exit = [&]() __aicore__ {
            const uint64_t signal_begin = percounter_task_event_clock(cfg);
            percounter_signal_calendar_barrier(exit_kind);
            percounter_record_barrier_interval(cfg, PercounterTaskEventKind::HandoffSignalBarrier, entry, signal_begin);
        };
        if (control) {
            percounter_memory_barrier();
            if (sample) {
                // A control row runs no kernel. Zero would mark the entire sample as incomplete.
                const uint64_t cycles = get_sys_cnt_aicore();
                sample->start = cycles;
                sample->end = cycles;
            }
        } else {
            if (cfg.args_dump_enabled &&
                !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::BEFORE_DISPATCH))
                return false;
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
            if (cfg.args_dump_enabled &&
                !calendar_args_dump_boundary(cfg, extra->task_id, ArgsDumpStage::AFTER_COMPLETION))
                return false;
        }
        if (control || cfg.args_dump_enabled) publish_completion(false);
        if (exit_tag) {
            if (!completion_signaled) signal_exit();
            const uint64_t wait_begin = percounter_task_event_clock(cfg);
            percounter_wait_calendar_barrier(exit_kind);
            percounter_publish_barrier_progress(cfg, exit_kind, CALENDAR_RELAY_EXIT_SLOT, i + 1, actions);
            percounter_record_barrier_interval(cfg, PercounterTaskEventKind::HandoffWaitBarrier, entry, wait_begin);
        }
        // Start the next receive while binding the successor. A prefix is
        // the first generation and must be consumed before its entry.
        if (has_barriers && !cfg.task_timing_slots && !cfg.args_dump_enabled && i + 1 < lane.row_count &&
            (rows[i + 1].flags & CALENDAR_EXEC_BARRIER_RECEIVE)) {
            const uint32_t next = rows[i + 1].dispatch_and_barriers;
            const auto kind = calendar_decode_barrier(next & CALENDAR_BARRIER_TAG_MASK, cube, true);
            if (kind == CalendarBarrierKind::None) return false;
            percounter_signal_calendar_barrier(
                (next & CALENDAR_MIX_PREFIX) ? percounter_calendar_prefix(next, cube) : kind
            );
            preissued = true;
        }
        if (sample) dcci(sample, SINGLE_CACHE_LINE, CACHELINE_OUT);
        percounter_record_task_event(
            cfg, PercounterTaskEventKind::LocalRetired, entry, percounter_detail_event_clock(cfg)
        );
        percounter_commit_task_timing(cfg);
    }
    if (diagnostics) percounter_memory_barrier();
    return percounter_calendar_wait_exit(cfg, image, bytes, lane.exit_wait_offset, lane.exit_wait_count);
}

inline __aicore__ void
percounter_calendar_loop(const LaneConfig &cfg, const __gm__ CalendarRangeHeader *calendar, uint64_t capacity) {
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
        !lanes || calendar->boundary_count || calendar->graph_order_offset || calendar->has_deferred_tasks ||
        (barriers &&
         !percounter_calendar_table<CalendarBarrierKind>(image, bytes, calendar->barrier_kinds_offset, barriers)) ||
        !percounter_calendar_execute_lane(cfg, image, bytes, lanes[cfg.worker_id], barriers != 0))
        percounter_fail(cfg, SchedulerGraphResult::INVALID_ARGUMENTS);
}
