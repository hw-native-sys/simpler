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

#include "wse/urma_types.h"
#include <chrono>
#include <optional>
#include <cstddef>
#include <type_traits>

namespace wse {
class GroupRun;

// Initial requests and progress messages use separate slot pools. A message
// is consumed independently of the lifetime of the logical request or grant.
class UrmaTransport {
public:
    static constexpr uint32_t Depth = 8;
    enum class Kind : uint32_t { Reserve, ReadRequest, Grant, StageReady, Ack, Done };
    struct Grant {
        uint64_t offset, bytes, generation;
    };
    struct Packet {
        Kind kind;
        uint64_t id, sequence;
        UrmaTransfer transfer;  // peer_rank names the original request target throughout the exchange.
        Grant grant{};
        bool from_graph{};  // Graph instances are local to each Device.
    };
    static constexpr bool initial(Kind kind) { return kind == Kind::Reserve || kind == Kind::ReadRequest; }

    static size_t storage_bytes(uint32_t count);
    explicit UrmaTransport(GroupRun &group);
    UrmaTransport(const UrmaTransport &) = delete;
    UrmaTransport &operator=(const UrmaTransport &) = delete;

    uint32_t rank() const { return self_; }
    uint32_t size() const { return count_; }
    uint32_t device(uint32_t rank) const;
    bool send(uint32_t peer, const Packet &packet);
    std::optional<Packet> receive(uint32_t peer, bool initial);
    bool traffic_empty() const;
    using Clock = std::chrono::steady_clock;
    // Observe or wake this Device only. Peer messages and group lifecycle
    // transitions route their wakeups internally.
    uint32_t snapshot() const;
    void wake() noexcept;
    void wait(uint32_t observed, Clock::time_point deadline, bool ignore_cancel = false) const;
    // Successful commit authorization is ordered before the first cancellation.
    bool try_commit() noexcept;
    bool cancel() noexcept;
    bool failed() const noexcept;
    enum class Phase : uint32_t { Active = 1, Retired = 2, Quiesced = 4 };
    void advance(Phase phase) noexcept;
    bool all_retired() const noexcept;
    bool all_quiesced() const noexcept;
    void check_peers() const;

private:
    struct Endpoint;
    void wake_peer(uint32_t peer) noexcept;
    void wake_all() noexcept;
    GroupRun &group_;
    const uint32_t self_, count_;
    Endpoint *peers_;
    uint64_t order_ = 0;
};
static_assert(std::is_trivially_copyable_v<UrmaTransport::Packet> && std::is_standard_layout_v<UrmaTransport::Packet>);

namespace detail {
struct UrmaSlot {
    uint32_t target;
    uint64_t order;
    UrmaTransport::Packet message;
};
static_assert(std::is_trivially_copyable_v<UrmaSlot> && std::is_standard_layout_v<UrmaSlot>);

template <class Load>
UrmaSlot *oldest_urma_slot(UrmaSlot (&slots)[UrmaTransport::Depth], uint32_t target, Load load) {
    UrmaSlot *next = nullptr;
    auto scan = [&] {
        for (auto &slot : slots)
            if (load(slot.target) == target && (!next || slot.order < next->order)) next = &slot;
    };
    scan();
    if (!next) return nullptr;
    // The first scan may miss an older message published into an already
    // visited slot. Acquiring any candidate's target also observes all
    // earlier publications by this single sender. Before releasing a slot,
    // scan again: only this receiver can clear its older targeted slots,
    // and any concurrently published messages have a higher order.
    scan();
    return next;
}
}  // namespace detail
}  // namespace wse
