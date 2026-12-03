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

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "common/device_run_result.h"
#include "common/unified_log.h"

namespace simpler::percounter {

enum class UrmaWatchdogSample : uint8_t {
    MetadataUnavailable,
    NoBinding,
    BindingShape,
    Row,
    Workspace,
    QueueTable,
    QueueShape,
    TailReached,
    TargetOutsideWindow,
    PrefixReady,
    ScanCapped,
    CqePending,
    CqeError,
};

inline constexpr uint32_t URMA_WATCHDOG_PAYLOAD_VERSION = 3;
inline constexpr uint32_t URMA_WATCHDOG_MAX_TOKENS = 2;
inline constexpr uint32_t URMA_WATCHDOG_SAMPLED = 1;
inline constexpr uint32_t URMA_WATCHDOG_INVALID_REGION = 2;
inline constexpr uint32_t URMA_WATCHDOG_CALENDAR = 4;

enum : uint32_t {
    CALENDAR_WATCHDOG_INVALID = 1U << 0,
    CALENDAR_WATCHDOG_COUNTERS_CAPPED = 1U << 1,
    CALENDAR_WATCHDOG_ROWS_CAPPED = 1U << 2,
    CALENDAR_WATCHDOG_WAIT_UNOBSERVED = 1U << 3,
    CALENDAR_WATCHDOG_TASK = 1U << 4,
    CALENDAR_WATCHDOG_ROW = 1U << 5,
    CALENDAR_WATCHDOG_WAIT = 1U << 6,
    CALENDAR_WATCHDOG_COLLECTIVE = 1U << 7,
    CALENDAR_WATCHDOG_NEXT_ROW = 1U << 8,
    CALENDAR_WATCHDOG_SETTLED_TOKEN = 1U << 9,
    CALENDAR_WATCHDOG_SETTLED_QUEUE = 1U << 10,
    CALENDAR_WATCHDOG_SLOTS_CAPPED = 1U << 11,
};

struct UrmaWatchdogToken {
    uint64_t group_ref;
    uint64_t group_owner;
    uint64_t pending_mask;
    uint64_t receipt;
    uint64_t row_owner;
    uint32_t sender_plus_one;
    uint32_t entry;
    uint32_t row;
    uint32_t target_bb;
    uint32_t target_cqe;
    uint32_t local_rank;
    uint32_t peer_rank;
    uint32_t sq_head;
    uint32_t sq_tail;
    uint32_t submitted_cqe;
    uint32_t cq_tail;
    uint32_t sq_depth;
    uint32_t cq_depth;
    uint32_t first_nonready_cqe;
    uint32_t first_nonready_status;
    UrmaWatchdogSample sample;
    uint8_t rank_sampled;
    uint8_t row_owner_sampled;
    uint8_t queue_sampled;
};

struct UrmaWatchdogSnapshotHeader {
    uint64_t registered;
    uint64_t settled;
    uint32_t version;
    uint32_t record_limit;
    uint32_t token_count;
    uint32_t flags;
};

struct CalendarWatchdogState {
    uint64_t inputs_remaining;
    uint64_t collective_stage;
    uint64_t phase_lock;
    uint64_t settled_group;
    uint32_t flags;
    uint32_t counters_examined;
    uint32_t task;
    uint32_t observed;
    uint32_t target;
    uint32_t worker;
    uint32_t row;
    uint32_t wait_task;  // Only a deferred wait encodes its producer.
    uint32_t wait_observed;
    uint32_t wait_target;
    uint32_t collective_task;
    uint32_t collective_row;
    uint32_t choices_empty;
    uint32_t choices_this;
    uint32_t choices_other;
    uint32_t choices_reserved;
    uint32_t choices_granted;
    uint32_t choices_arrived;
    uint32_t choices_released;
    uint32_t unarrived_choice_offset;
    uint32_t unarrived_row;
    uint32_t unarrived_worker;
    uint32_t settled_row;
    uint32_t settled_target_bb;
    uint32_t settled_target_cqe;
    uint32_t sq_head;
    uint32_t sq_tail;
    uint32_t submitted_cqe;
    uint32_t cq_tail;
};

struct UrmaWatchdogSnapshot {
    UrmaWatchdogSnapshotHeader header;
    // Pending URMA tokens and the settled-calendar observation share this storage.
    uint8_t body[URMA_WATCHDOG_MAX_TOKENS * sizeof(UrmaWatchdogToken)];
};

static_assert(
    std::is_trivially_copyable_v<UrmaWatchdogSnapshotHeader> && std::is_standard_layout_v<UrmaWatchdogSnapshotHeader>
);
static_assert(std::is_trivially_copyable_v<UrmaWatchdogToken> && std::is_standard_layout_v<UrmaWatchdogToken>);
static_assert(std::is_trivially_copyable_v<CalendarWatchdogState> && std::is_standard_layout_v<CalendarWatchdogState>);
static_assert(sizeof(CalendarWatchdogState) <= sizeof(UrmaWatchdogSnapshot::body));
static_assert(std::is_trivially_copyable_v<UrmaWatchdogSnapshot> && std::is_standard_layout_v<UrmaWatchdogSnapshot>);
static_assert(sizeof(UrmaWatchdogSnapshotHeader) == 32);
static_assert(sizeof(UrmaWatchdogToken) == 104);
static_assert(offsetof(UrmaWatchdogSnapshot, body) == sizeof(UrmaWatchdogSnapshotHeader));
static_assert(
    sizeof(UrmaWatchdogSnapshot) ==
    sizeof(UrmaWatchdogSnapshotHeader) + URMA_WATCHDOG_MAX_TOKENS * sizeof(UrmaWatchdogToken)
);
static_assert(sizeof(UrmaWatchdogSnapshot) <= DEVICE_RUN_RESULT_PAYLOAD_BYTES);

inline const char *urma_watchdog_sample_name(UrmaWatchdogSample sample) {
    switch (sample) {
    case UrmaWatchdogSample::MetadataUnavailable:
        return "queue-metadata-unavailable";
    case UrmaWatchdogSample::NoBinding:
        return "no-matched-binding";
    case UrmaWatchdogSample::BindingShape:
        return "binding-shape";
    case UrmaWatchdogSample::Row:
        return "row";
    case UrmaWatchdogSample::Workspace:
        return "workspace";
    case UrmaWatchdogSample::QueueTable:
        return "queue-table";
    case UrmaWatchdogSample::QueueShape:
        return "queue-shape";
    case UrmaWatchdogSample::TailReached:
        return "cq-tail-reached";
    case UrmaWatchdogSample::TargetOutsideWindow:
        return "target-outside-sampled-window";
    case UrmaWatchdogSample::PrefixReady:
        return "cq-prefix-ready";
    case UrmaWatchdogSample::ScanCapped:
        return "cq-scan-capped";
    case UrmaWatchdogSample::CqePending:
        return "cqe-not-ready";
    case UrmaWatchdogSample::CqeError:
        return "cqe-error";
    }
    return "unknown";
}

inline void log_calendar_watchdog_state(const CalendarWatchdogState &state) {
    LOG_ERROR(
        "A5 HBG calendar snapshot: counters_examined=%u invalid_metadata=%u counters_capped=%u slots_capped=%u "
        "row_search_capped=%u wait_unobserved=%u",
        state.counters_examined, (state.flags & CALENDAR_WATCHDOG_INVALID) != 0,
        (state.flags & CALENDAR_WATCHDOG_COUNTERS_CAPPED) != 0, (state.flags & CALENDAR_WATCHDOG_SLOTS_CAPPED) != 0,
        (state.flags & CALENDAR_WATCHDOG_ROWS_CAPPED) != 0, (state.flags & CALENDAR_WATCHDOG_WAIT_UNOBSERVED) != 0
    );
    if (state.flags & CALENDAR_WATCHDOG_TASK) {
        LOG_ERROR(
            "A5 HBG calendar snapshot: first_incomplete_counter task=%u observed=%u target=%u", state.task,
            state.observed, state.target
        );
    }
    if (state.flags & CALENDAR_WATCHDOG_ROW)
        LOG_ERROR(
            "A5 HBG calendar snapshot: located worker=%u range_row=%u task=%u", state.worker, state.row, state.task
        );
    if (state.flags & CALENDAR_WATCHDOG_WAIT) {
        LOG_ERROR(
            "A5 HBG calendar snapshot: first_pending_row_wait observed=%u target=%u", state.wait_observed,
            state.wait_target
        );
        if (state.wait_task != UINT32_MAX)
            LOG_ERROR("A5 HBG calendar snapshot: pending_defer_producer=%u", state.wait_task);
    }
    if (state.flags & CALENDAR_WATCHDOG_COLLECTIVE) {
        LOG_ERROR(
            "A5 HBG calendar snapshot: collective=%s task=%u range_row=%u inputs_remaining=%" PRIu64
            " collective_stage=%" PRIu64 " phase_lock=%" PRIu64 " choices_empty=%u choices_this=%u choices_other=%u",
            (state.flags & CALENDAR_WATCHDOG_NEXT_ROW) != 0 ? "next-scheduled-row" : "located-row",
            state.collective_task, state.collective_row, state.inputs_remaining, state.collective_stage,
            state.phase_lock, state.choices_empty, state.choices_this, state.choices_other
        );
        LOG_ERROR(
            "A5 HBG calendar snapshot: reserved=%u granted=%u arrived=%u released=%u", state.choices_reserved,
            state.choices_granted, state.choices_arrived, state.choices_released
        );
        if (state.unarrived_choice_offset != 0) {
            LOG_ERROR(
                "A5 HBG calendar snapshot: first_slot_before_arrival choice_offset=%u range_row=%u",
                state.unarrived_choice_offset, state.unarrived_row
            );
            if (state.unarrived_worker != UINT32_MAX)
                LOG_ERROR("A5 HBG calendar snapshot: first_slot_before_arrival_worker=%u", state.unarrived_worker);
        }
    }
    if (state.flags & CALENDAR_WATCHDOG_SETTLED_TOKEN) {
        LOG_ERROR(
            "A5 HBG URMA snapshot: settled_group=%" PRIu64 " first_token_row=%u target_bb=%u target_cqe=%u",
            state.settled_group, state.settled_row, state.settled_target_bb, state.settled_target_cqe
        );
        if (state.flags & CALENDAR_WATCHDOG_SETTLED_QUEUE) {
            LOG_ERROR(
                "A5 HBG URMA snapshot: settled_group_row=%u sq_head=%u sq_tail=%u submitted_cqe=%u cq_tail=%u",
                state.settled_row, state.sq_head, state.sq_tail, state.submitted_cqe, state.cq_tail
            );
        }
    }
}

inline void log_urma_watchdog_snapshot(const UrmaWatchdogSnapshot &snapshot) {
    const auto &header = snapshot.header;
    LOG_ERROR("A5 HBG defer snapshot: registered=%" PRIu64 " settled=%" PRIu64, header.registered, header.settled);
    if (header.flags & URMA_WATCHDOG_CALENDAR) {
        CalendarWatchdogState state{};
        std::memcpy(&state, snapshot.body, sizeof(state));
        log_calendar_watchdog_state(state);
        return;
    }
    if (header.registered <= header.settled) return;
    if ((header.flags & URMA_WATCHDOG_INVALID_REGION) != 0) {
        LOG_ERROR("A5 HBG defer snapshot: invalid completion region");
        return;
    }
    uint64_t group = 0;
    uint32_t groups = 0;
    for (uint32_t i = 0; i < header.token_count; ++i) {
        UrmaWatchdogToken token{};
        std::memcpy(&token, snapshot.body + i * sizeof(token), sizeof(token));
        if (token.group_ref != group) {
            ++groups;
            group = token.group_ref;
            LOG_ERROR(
                "A5 HBG defer snapshot: ref=%" PRIu64 " owner=%" PRIu64 " sender_plus_one=%u pending=0x%016" PRIx64,
                group, token.group_owner, token.sender_plus_one, token.pending_mask
            );
        }
        LOG_ERROR(
            "A5 HBG URMA snapshot: ref=%" PRIu64 " entry=%u row=%u target_bb=%u target_cqe=%u", group, token.entry,
            token.row, token.target_bb, token.target_cqe
        );
        if (token.row_owner_sampled) {
            LOG_ERROR(
                "A5 HBG URMA snapshot: row=%u local=%u peer=%u owner=%" PRIu64 " receipt_bb=%u receipt_cqe=%u",
                token.row, token.local_rank, token.peer_rank, token.row_owner, static_cast<uint32_t>(token.receipt),
                static_cast<uint32_t>(token.receipt >> 32)
            );
        } else if (token.rank_sampled) {
            LOG_ERROR(
                "A5 HBG URMA snapshot: row=%u local=%u peer=%u owner=unavailable", token.row, token.local_rank,
                token.peer_rank
            );
        }
        if (token.queue_sampled) {
            LOG_ERROR(
                "A5 HBG URMA snapshot: row=%u sq_head=%u sq_tail=%u submitted_cqe=%u cq_tail=%u sq_depth=%u "
                "cq_depth=%u",
                token.row, token.sq_head, token.sq_tail, token.submitted_cqe, token.cq_tail, token.sq_depth,
                token.cq_depth
            );
        }
        if (token.cq_depth != 0 &&
            (token.sample == UrmaWatchdogSample::CqePending || token.sample == UrmaWatchdogSample::CqeError)) {
            const uint32_t sequence = token.first_nonready_cqe;
            const uint32_t status = token.first_nonready_status;
            LOG_ERROR(
                "A5 HBG URMA snapshot: row=%u first_nonready_cqe=%u owner=%u empty_owner=%u status=0x%08x", token.row,
                sequence, (status >> 2) & 1u, (sequence / token.cq_depth) & 1u, status
            );
        }
        LOG_ERROR(
            "A5 HBG URMA snapshot: ref=%" PRIu64 " entry=%u sample=%s", group, token.entry,
            urma_watchdog_sample_name(token.sample)
        );
    }
    LOG_ERROR(
        "A5 HBG defer snapshot: sampled_groups=%u sampled_tokens=%u record_limit=%u", groups, header.token_count,
        header.record_limit
    );
}

inline bool log_urma_watchdog_payload(const void *data, size_t bytes) {
    if (data == nullptr || (bytes != sizeof(UrmaWatchdogSnapshot) && bytes != sizeof(UrmaWatchdogSnapshotHeader)))
        return false;
    UrmaWatchdogSnapshot snapshot{};
    std::memcpy(&snapshot, data, bytes);
    const auto &header = snapshot.header;
    if (header.version != URMA_WATCHDOG_PAYLOAD_VERSION || header.token_count > URMA_WATCHDOG_MAX_TOKENS) return false;
    if (bytes == sizeof(UrmaWatchdogSnapshotHeader)) {
        if (header.flags != 0 || header.token_count != 0) return false;
        LOG_ERROR("A5 HBG URMA terminal: no supervisor no-progress snapshot for this timeout");
        return true;
    }
    if ((header.flags & URMA_WATCHDOG_SAMPLED) == 0 ||
        (header.flags & ~(URMA_WATCHDOG_SAMPLED | URMA_WATCHDOG_INVALID_REGION | URMA_WATCHDOG_CALENDAR)) != 0)
        return false;
    if ((header.flags & URMA_WATCHDOG_CALENDAR) != 0 &&
        (header.registered != header.settled || header.token_count != 0 ||
         (header.flags & URMA_WATCHDOG_INVALID_REGION)))
        return false;
    LOG_ERROR("A5 HBG URMA snapshot from Run terminal");
    log_urma_watchdog_snapshot(snapshot);
    return true;
}

}  // namespace simpler::percounter
