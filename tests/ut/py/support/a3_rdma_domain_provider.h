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

#include <cassert>
#include <unordered_map>
#include "acl/acl.h"
#include "pto/comm/async/rdma/rdma_workspace_config.hpp"
#include "pto/comm/async/rdma/backends/in_die/in_die_types.hpp"
#include "pto/comm/async/rdma/rdma_workspace_types.hpp"

namespace rdma_fixture {
inline bool fail_initialization = false;
using WorkspaceMutation = void (*)(pto::comm::rdma::RdmaInfo &, pto::comm::rdma::RdmaMemInfo *);
inline WorkspaceMutation mutate_workspace = nullptr;
inline int providers = 0;
inline pto::comm::rdma::WorkspaceConfig last_config;
inline bool device_only_counters = false;
inline uint64_t next_counter_address = UINT64_C(0xe00000000000);
inline std::unordered_map<uint64_t, uint32_t *> counter_addresses;

inline uint32_t &counter_value(uint64_t address) {
    const auto found = counter_addresses.find(address);
    return found == counter_addresses.end() ? *reinterpret_cast<uint32_t *>(address) : *found->second;
}
}  // namespace rdma_fixture

namespace pto::comm::rdma {

enum class WorkspaceInitResult : uint8_t { DISABLED = 0, READY, ERROR };

class RdmaWorkspaceManager {
public:
    ~RdmaWorkspaceManager() {
        for (const auto address : opaque_counters_)
            rdma_fixture::counter_addresses.erase(address);
        if (addr_ != nullptr) --rdma_fixture::providers;
    }
    static WorkspaceInitResult Preflight() { return WorkspaceInitResult::READY; }
    static aclError GetWorkspaceSize(uint32_t ranks, uint64_t *bytes, uint32_t qp_num) {
        assert(ranks > 0 && qp_num > 0);
        *bytes = 65536;
        return ACL_SUCCESS;
    }
    void SetTraceId(uint32_t) {}
    void *GetWorkspaceAddr() const { return addr_; }
    uint64_t GetWorkspaceSize() const { return 65536; }

    WorkspaceInitResult Init(const WorkspaceConfig &config, void *address, uint64_t bytes) {
        assert(bytes == 65536 && config.symmetricAddr != nullptr && config.symmetricSize == 4096);
        assert(config.rankId < config.rankCount && config.peerIps.size() == config.rankCount);
        assert(config.peerPhyIds.size() == config.rankCount && config.peerSymAddrs.size() == config.rankCount);
        assert(config.peerPhyIds[config.rankId] == config.phyId);
        assert(config.peerIps[config.rankId] == config.localIp);
        assert(config.peerSymAddrs[config.rankId] == reinterpret_cast<uint64_t>(config.symmetricAddr));
        rdma_fixture::last_config = config;
        addr_ = address;
        ++rdma_fixture::providers;
        if (rdma_fixture::fail_initialization) return WorkspaceInitResult::ERROR;
        auto &header = *static_cast<RdmaInfo *>(address);
        header = {};
        header.magic = kRdmaWorkspaceMagic;
        header.version = kRdmaWorkspaceVersion;
        header.backend = RdmaBackend::IN_DIE;
        header.rankCount = config.rankCount;
        header.qpNum = config.qpNum;
        header.sqPtr = reinterpret_cast<uint64_t>(address) + sizeof(header);
        header.scqPtr = header.sqPtr;
        header.memPtr = header.sqPtr + uint64_t(config.rankCount) * config.qpNum * sizeof(in_die::Queue);
        counters_.resize(size_t(config.rankCount) * config.qpNum);
        auto *queues = reinterpret_cast<in_die::Queue *>(header.sqPtr);
        const auto counter_address = [this](uint32_t &value) {
            if (!rdma_fixture::device_only_counters) return reinterpret_cast<uint64_t>(&value);
            const auto address = rdma_fixture::next_counter_address;
            rdma_fixture::next_counter_address += sizeof(value);
            assert(rdma_fixture::counter_addresses.emplace(address, &value).second);
            opaque_counters_.push_back(address);
            return address;
        };
        for (size_t index = 0; index < counters_.size(); ++index) {
            auto &queue = queues[index];
            queue = {};
            if (index / config.qpNum == config.rankId) continue;
            queue.sq.head = counter_address(counters_[index].head);
            queue.sq.tail = counter_address(counters_[index].sq_tail);
            queue.cq.tail = counter_address(counters_[index].cq_tail);
            queue.sq.depth = queue.cq.depth = 8192;
            queue.sq.stride = 64;
            queue.cq.stride = 32;
        }
        auto *memory = reinterpret_cast<RdmaMemInfo *>(header.memPtr);
        for (uint32_t peer = 0; peer < config.rankCount; ++peer)
            memory[peer] = {config.symmetricSize, config.peerSymAddrs[peer], 1, 2};
        if (rdma_fixture::mutate_workspace != nullptr) rdma_fixture::mutate_workspace(header, memory);
        return WorkspaceInitResult::READY;
    }

private:
    struct Counters {
        uint32_t head = 0;
        uint32_t sq_tail = 0;
        uint32_t cq_tail = 0;
    };
    std::vector<Counters> counters_;
    std::vector<uint64_t> opaque_counters_;
    void *addr_ = nullptr;
};

}  // namespace pto::comm::rdma
