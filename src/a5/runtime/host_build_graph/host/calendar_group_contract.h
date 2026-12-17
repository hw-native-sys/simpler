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

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <map>
#include <tuple>
#include <type_traits>
#include <vector>

#include "calendar_phases.h"
#include "common/unified_log.h"
#include "common/calendar_phase_exchange.h"

namespace simpler::percounter::calendar_group {

constexpr size_t max_packet = 512 * 1024;
constexpr uint32_t max_ranks = 64;
constexpr uint32_t required_caps = CALENDAR_GROUP_STORAGE | CALENDAR_GROUP_CONTROLLED;

inline bool valid_group(const CalendarPhaseGroup &g, uint32_t samples) {
    return g.group_id && g.generation && g.attempt && g.storage_identity && g.size >= 2 && g.size <= max_ranks &&
           g.rank < g.size && g.prepared && (g.capabilities & required_caps) == required_caps &&
           g.plan_version != UINT64_MAX && (samples == 0 || samples == 1 || samples == 3) &&
           (!(g.capabilities & CALENDAR_GROUP_TRAIN) || (g.plan_version && samples));
}

// Control data is small and fixed-width. The coordinator alone receives port
// declarations. No device address enters the payload.
struct PacketHeader {
    uint64_t domain, generation, storage, attempt, version;
    uint32_t rank, members, samples, bytes;
};
static_assert(std::is_trivially_copyable_v<PacketHeader> && std::is_standard_layout_v<PacketHeader>);

inline bool gather_packet(
    const CalendarPhaseGroup &g, uint32_t samples, const std::vector<uint8_t> &bytes,
    std::vector<PacketHeader> &headers, std::vector<uint8_t> &payload, size_t &stride
) {
    if (!g.allgather || !g.gather || bytes.size() > max_packet) return false;
    const PacketHeader header{g.group_id, g.generation,   g.storage_identity,
                              g.attempt,  g.plan_version, g.rank,
                              g.size,     samples,        static_cast<uint32_t>(bytes.size())};
    headers.resize(g.size);
    if (g.allgather(g.context, &header, sizeof(header), headers.data(), g.size * sizeof(header))) return false;
    stride = 1;
    for (uint32_t r = 0; r < g.size; ++r) {
        const auto &h = headers[r];
        if (h.domain != g.group_id || h.generation != g.generation || h.storage != g.storage_identity ||
            h.attempt != g.attempt || h.version != g.plan_version || h.rank != r || h.members != g.size ||
            h.samples != samples || h.bytes > max_packet || (r == g.rank && h.bytes != bytes.size()))
            return false;
        stride = std::max(stride, static_cast<size_t>(h.bytes));
    }
    std::vector<uint8_t> padded(stride);
    std::copy(bytes.begin(), bytes.end(), padded.begin());
    if (!g.rank) payload.resize(g.size * stride);
    return !g.gather(g.context, padded.data(), stride, g.rank ? nullptr : payload.data(), payload.size());
}

// The coordinator checks routes. Block ranges are validated on the
// owning rank against the actual task shape and physical lane order.
struct ProgressPort {
    uint64_t participants, peers;
    uint32_t round;
    CalendarPortRole role;
    uint32_t contribution, window, predecessor, block_count;
};
static_assert(std::is_trivially_copyable_v<ProgressPort> && std::is_standard_layout_v<ProgressPort>);

struct Round {
    uint64_t participants, seen;
    uint32_t predecessor;
};

// Logical source and destination distinguish independent contributions to
// different peers, even if both publishers use the same role selector.
using Route = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
inline bool match_ports(const std::vector<PacketHeader> &headers, const std::vector<uint8_t> &payload, size_t stride) {
    if (headers.empty() || headers.size() > max_ranks || !stride || stride > max_packet ||
        payload.size() != headers.size() * stride)
        return false;
    const uint64_t members = UINT64_MAX >> (64 - headers.size());
    std::map<uint32_t, Round> rounds;
    std::map<Route, uint32_t> routes;
    for (uint32_t rank = 0; rank < headers.size(); ++rank) {
        const auto bytes = headers[rank].bytes;
        if (bytes > stride || bytes % sizeof(ProgressPort)) return false;
        for (size_t offset = 0; offset < bytes; offset += sizeof(ProgressPort)) {
            ProgressPort p;
            std::memcpy(&p, payload.data() + rank * stride + offset, sizeof(p));
            if (!p.round || p.predecessor >= p.round || !p.window || !p.peers || (p.peers & ~p.participants) ||
                !(p.participants & (uint64_t{1} << rank)) || (p.participants & ~members) ||
                p.role < CalendarPortRole::Publish || p.role > CalendarPortRole::Receive || !p.block_count) {
                LOG_ERROR(
                    "A5 Calendar UNPROVEN invalid port attempt=%" PRIu64
                    " rank=%u round=%u predecessor=%u window=%u role=%u blocks=%u participants=%" PRIx64
                    " peers=%" PRIx64,
                    headers.front().attempt, rank, p.round, p.predecessor, p.window, static_cast<uint32_t>(p.role),
                    p.block_count, p.participants, p.peers
                );
                return false;
            }
            auto &round = rounds.try_emplace(p.round, Round{p.participants, 0, p.predecessor}).first->second;
            if (round.participants != p.participants || round.predecessor != p.predecessor) {
                LOG_ERROR(
                    "A5 Calendar UNPROVEN inconsistent round attempt=%" PRIu64
                    " rank=%u round=%u predecessor=%u expected_predecessor=%u participants=%" PRIx64
                    " expected_participants=%" PRIx64,
                    headers.front().attempt, rank, p.round, p.predecessor, round.predecessor, p.participants,
                    round.participants
                );
                return false;
            }
            round.seen |= uint64_t{1} << rank;
            const bool receive = p.role == CalendarPortRole::Receive;
            for (uint64_t peers = p.peers; peers; peers &= peers - 1) {
                const uint32_t peer = __builtin_ctzll(peers);
                const Route route{p.round, p.contribution, p.window, receive ? peer : rank, receive ? rank : peer};
                auto &roles = routes[route];
                if (!receive && (roles & 1)) {
                    LOG_ERROR(
                        "A5 Calendar UNPROVEN duplicate publish attempt=%" PRIu64
                        " round=%u contribution=%u window=%u src=%u dst=%u",
                        headers.front().attempt, p.round, p.contribution, p.window, rank, peer
                    );
                    return false;
                }
                roles |= receive ? 2 : 1;
                if (routes.size() > max_packet / 2) return false;
            }
        }
    }
    for (const auto &[id, round] : rounds) {
        if (round.seen == round.participants && (!round.predecessor || rounds.count(round.predecessor))) continue;
        LOG_ERROR(
            "A5 Calendar UNPROVEN incomplete round attempt=%" PRIu64
            " round=%u predecessor=%u missing_participants=%" PRIx64,
            headers.front().attempt, id, round.predecessor, round.participants & ~round.seen
        );
        return false;
    }
    for (const auto &[route, roles] : routes) {
        if (roles == 3) continue;
        const auto &[round, contribution, window, source, destination] = route;
        LOG_ERROR(
            "A5 Calendar UNPROVEN missing=%s attempt=%" PRIu64 " round=%u contribution=%u window=%u src=%u dst=%u",
            roles == 1 ? "receive" : "publish", headers.front().attempt, round, contribution, window, source,
            destination
        );
        return false;
    }
    return !routes.empty();
}

inline bool validate_contract(const CalendarPhaseGroup &g, uint32_t samples, const std::vector<CalendarPhase> &phases) {
    std::vector<uint8_t> bytes;
    uint32_t previous_wait = 0;
    for (size_t i = 0; i < phases.size(); ++i) {
        uint32_t last_wait = previous_wait;
        for (const auto &row : phases[i].contract.communication) {
            for (const auto &p : row.ports) {
                if (p.role == CalendarPortRole::Receive) last_wait = std::max(last_wait, p.round);
                else if (p.round <= previous_wait) {
                    LOG_ERROR(
                        "A5 Calendar UNPROVEN late publish attempt=%" PRIu64
                        " rank=%u phase=%zu round=%u previous_wait=%u task=%d window=%u",
                        g.attempt, g.rank, i, p.round, previous_wait, row.task, p.window
                    );
                    return false;
                }
                const ProgressPort route{p.participants, p.peers,  p.round,       p.role,
                                         p.contribution, p.window, p.predecessor, p.block_count};
                if (bytes.size() > max_packet - sizeof(route)) return false;
                const auto *data = reinterpret_cast<const uint8_t *>(&route);
                bytes.insert(bytes.end(), data, data + sizeof(route));
            }
        }
        previous_wait = last_wait;
    }
    size_t stride = 0;
    std::vector<uint8_t> payload;
    std::vector<PacketHeader> headers;
    if (!gather_packet(g, samples, bytes, headers, payload, stride)) return false;
    uint32_t valid = !g.rank && match_ports(headers, payload, stride);
    std::vector<uint32_t> replies(g.size);
    return !g.allgather(g.context, &valid, sizeof(valid), replies.data(), sizeof(valid) * g.size) &&
           replies.front() == 1;
}

}  // namespace simpler::percounter::calendar_group
