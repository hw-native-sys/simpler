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
#include <string>
#include <vector>

namespace wse {
inline constexpr bool urma_permits(UrmaAccess granted, UrmaAccess requested) {
    return granted == requested ||
           (granted == UrmaAccess::ReadWrite && (requested == UrmaAccess::Read || requested == UrmaAccess::Write));
}

// Only descriptors cross this queue. The remote service acknowledges a committed
// Write or grants a Read. Payloads stay in the registered SRAM and GM windows.
class UrmaTransport {
public:
    static constexpr uint32_t Depth = 8;
    static constexpr uint64_t PayloadBytes = 256 * 1024;
    static constexpr uint32_t MaxWindows = 1024;
    struct Packet {
        uint32_t destination;
        uint64_t sequence;
        UrmaTransfer transfer;
    };
    struct Region {
        uint32_t core, id, generation;
        UrmaAccess access;
        uint64_t bytes, source_offset;
        UrmaMemory memory;
    };
    UrmaTransport(
        const std::string &path, const std::vector<int32_t> &devices, uint32_t device, const UrmaRegistration *windows,
        size_t count, const std::vector<SramAllocation> &allocations, MemoryWindow home_gm = {}
    );
    ~UrmaTransport();
    UrmaTransport(const UrmaTransport &) = delete;
    UrmaTransport &operator=(const UrmaTransport &) = delete;

    uint32_t index(uint32_t device) const;
    size_t size() const { return devices_.size(); }
    const Region &resolve(UrmaWindow window, UrmaAccess access) const;
    Packet &outgoing(uint32_t slot);
    void publish(uint32_t slot);
    bool acknowledged(uint32_t slot) const;
    Packet *incoming(uint32_t peer);
    void commit(uint32_t peer, Packet &packet);

    using Clock = std::chrono::steady_clock;
    uint32_t snapshot() const;
    void wake() noexcept;
    void wait(uint32_t observed, Clock::time_point deadline) const;
    void cancel() noexcept;
    bool failed() const noexcept;
    void retire() noexcept;
    bool drained() const noexcept;
    void check_peers() const;
    void detach() noexcept;

private:
    struct Header;
    struct Endpoint;
    std::string path_;
    const std::vector<int32_t> devices_;
    const uint32_t self_;
    std::vector<uint64_t> sent_, received_;
    size_t bytes_;
    int fd_ = -1;
    Header *header_ = nullptr;
    Endpoint *peers_ = nullptr;
};
}  // namespace wse
