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
#include "wse/global_address.h"
#include <chrono>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace wse {
// The transport uses L3 addresses and trace endpoint Core metadata. A remote
// GM endpoint without a notification has no Core; -1 denotes that case.
struct UrmaWireTransfer {
    uint64_t src_addr, dst_addr;
    int32_t src_core, dst_core;
    uint64_t rows, row_bytes, src_stride_bytes, dst_stride_bytes;
    uint64_t notify_addr = 0;
    uint32_t notify_value = 0;
    UrmaOperation operation = UrmaOperation::Write;
};
static_assert(std::is_trivially_copyable_v<UrmaWireTransfer> && std::is_standard_layout_v<UrmaWireTransfer>);

// Initial requests and progress messages use separate slot pools. A message
// is consumed independently of the lifetime of the logical request or grant.
class UrmaTransport {
public:
    static constexpr uint32_t Depth = 8;
    enum class Kind : uint32_t { Reserve, ReadRequest, Notify, Grant, StageReady, Ack, Done };
    struct Grant {
        uint64_t offset, bytes, generation;
    };
    struct Packet {
        Kind kind;
        uint64_t id, sequence;
        UrmaWireTransfer transfer;
        Grant grant{};
    };
    static constexpr bool initial(Kind kind) {
        return kind == Kind::Reserve || kind == Kind::ReadRequest || kind == Kind::Notify;
    }

    UrmaTransport(const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t ticket_count);
    ~UrmaTransport();
    UrmaTransport(const UrmaTransport &) = delete;
    UrmaTransport &operator=(const UrmaTransport &) = delete;

    uint32_t index(uint32_t device) const;
    uint32_t device(uint32_t index) const { return devices_.at(index); }
    size_t size() const { return devices_.size(); }
    uint32_t ticket_capacity(uint32_t peer) const;
    bool send(uint32_t peer, const Packet &packet);
    std::optional<Packet> receive(uint32_t peer, bool initial);
    bool traffic_empty() const;
    using Clock = std::chrono::steady_clock;
    uint32_t snapshot() const;
    void wake() noexcept;
    void wait(uint32_t observed, Clock::time_point deadline, bool ignore_cancel = false) const;
    // Successful commit authorization is ordered before the first cancellation.
    bool try_commit() noexcept;
    bool cancel() noexcept;
    bool failed() const noexcept;
    void activate() noexcept;
    void retire() noexcept;
    bool drained() const noexcept;
    void quiesce() noexcept;
    bool all_participants_quiesced() const noexcept;
    bool all_quiesced() const noexcept;
    void check_peers() const;
    void detach() noexcept;

private:
    struct Header;
    struct Endpoint;
    std::string path_;
    const std::vector<int32_t> devices_;
    const uint32_t self_;
    uint64_t order_ = 0;
    size_t bytes_;
    int fd_ = -1;
    Header *header_ = nullptr;
    Endpoint *peers_ = nullptr;
};
static_assert(std::is_trivially_copyable_v<UrmaTransport::Grant> && std::is_standard_layout_v<UrmaTransport::Grant>);
static_assert(std::is_trivially_copyable_v<UrmaTransport::Packet> && std::is_standard_layout_v<UrmaTransport::Packet>);
}  // namespace wse
