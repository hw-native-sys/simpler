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

#include <pto/pto-inst.hpp>
#include <pto/comm/async/rdma/rdma_async_intrin.hpp>

namespace simpler::comm::async::rdma {

inline __aicore__ __gm__ pto::comm::rdma::RdmaInfo *
ranked_workspace(__gm__ uint8_t *workspace, uint32_t peer_rank, uint32_t local_rank) {
    auto *info = reinterpret_cast<__gm__ pto::comm::rdma::RdmaInfo *>(workspace);
    if (reinterpret_cast<uint64_t>(workspace) % alignof(pto::comm::rdma::RdmaInfo) != 0 ||
        !pto::comm::rdma::IsWorkspaceHeaderValid(info) || peer_rank >= info->rankCount ||
        local_rank >= info->rankCount || local_rank == peer_rank || info->memPtr == 0 ||
        info->memPtr % alignof(pto::comm::rdma::RdmaMemInfo) != 0)
        return nullptr;
    return info;
}

}  // namespace simpler::comm::async::rdma

// Preserve the view's shape and stride while rebasing its address onto the peer's registered window.
template <typename Tensor>
inline __aicore__ Tensor
RdmaPeerTensor(Tensor view, __gm__ uint8_t *workspace, uint32_t peer_rank, uint32_t local_rank) {
    auto *info = simpler::comm::async::rdma::ranked_workspace(workspace, peer_rank, local_rank);
    uint64_t peer_addr = 0;
    if (info != nullptr) {
        const auto *memory = reinterpret_cast<__gm__ const pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
        const auto &local = memory[local_rank];
        const auto &peer = memory[peer_rank];
        const uint64_t addr = reinterpret_cast<uint64_t>(view.data());
        const uint64_t offset = addr - local.addr;
        if (local.addr != 0 && peer.addr != 0 && addr >= local.addr && offset < local.size && offset < peer.size &&
            peer.addr <= UINT64_MAX - offset)
            peer_addr = peer.addr + offset;
    }
    pto::TASSIGN(view, reinterpret_cast<typename Tensor::DType *>(peer_addr));
    return view;
}
