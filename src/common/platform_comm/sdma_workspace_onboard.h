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

#include <memory>

#include "acl/acl.h"
#include "common/unified_log.h"
#include "platform_comm/comm.h"
#include "platform_comm/comm_context.h"
#include "pto/comm/workspace.hpp"

namespace sdma_workspace_onboard {

// A failed init may leave a manager alive before it binds its allocation.
// Keep both under the Worker until teardown, independent of any communicator.
struct SdmaWorkspaceOwner {
    pto::comm::Workspace workspace{};
    void *allocation = nullptr;
    bool reclamation_unconfirmed = false;
};

inline int
provision(uint32_t required_mask, uint64_t *addr_out, int count, void **handle_out, size_t prefix_bytes = 0) {
    if (!addr_out || !handle_out || count < 0) return -1;
    *handle_out = nullptr;
    for (int i = 0; i < count; ++i)
        addr_out[i] = 0;
    const uint32_t supported = dma_workspace_supported_mask();
    if ((required_mask & ~supported) != 0) return -1;
    if ((required_mask & (uint32_t{1} << DMA_WORKSPACE_SDMA)) == 0) return 0;
    if (count <= DMA_WORKSPACE_SDMA) return -1;
    try {
        auto owner = std::make_unique<SdmaWorkspaceOwner>();
        pto::comm::WorkspaceRequest req{};
        uint64_t workspace_size = 0;
        const aclError size_status =
            pto::comm::PtoCommGetWorkspaceSize(pto::comm::DmaEngine::SDMA, req, &workspace_size);
        if (size_status != ACL_SUCCESS || workspace_size == 0) {
            LOG_ERROR("dma_workspace_provision: SDMA GetWorkspaceSize failed");
            return -1;
        }
        if (workspace_size > SIZE_MAX - prefix_bytes ||
            aclrtMalloc(&owner->allocation, workspace_size + prefix_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            LOG_ERROR("dma_workspace_provision: workspace aclrtMalloc failed");
            return -1;
        }
        auto *workspace_addr = static_cast<uint8_t *>(owner->allocation) + prefix_bytes;
        const aclError status = pto::comm::CreateWorkspace(
            pto::comm::DmaEngine::SDMA, req, workspace_addr, workspace_size, &owner->workspace,
            pto::comm::WorkspaceFailurePolicy::Retain
        );
        if (status != ACL_SUCCESS) {
            if (owner->workspace.impl != nullptr) {
                // Init creates STARS streams before binding the workspace, so a
                // null workspace address can still mean partial stream ownership.
                // Retain the manager and the workspace: destroying either on an
                // error-state card can stall. AbandonWorkspace only clears the
                // descriptor, and the caller never sees this handle.
                if (owner->workspace.addr == nullptr && aclrtFree(owner->allocation) == ACL_SUCCESS) {
                    owner->allocation = nullptr;
                }
                owner->reclamation_unconfirmed = true;
                *handle_out = owner.release();
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            if (aclrtFree(owner->allocation) != ACL_SUCCESS) {
                // The manager was never created, but the allocation is still
                // live. Hand it back so the runner can retain it.
                owner->reclamation_unconfirmed = true;
                *handle_out = owner.release();
                return COMM_RECLAMATION_UNCONFIRMED;
            }
            owner->allocation = nullptr;
            return -1;
        }
        const uint64_t addr = reinterpret_cast<uint64_t>(owner->workspace.addr);
        if (addr == 0 || owner->workspace.bytes == 0) {
            owner->reclamation_unconfirmed = true;
            *handle_out = owner.release();
            LOG_ERROR("dma_workspace_provision: manager returned an empty workspace");
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        addr_out[DMA_WORKSPACE_SDMA] = addr;
        *handle_out = owner.release();
        return 0;
    } catch (...) {
        LOG_ERROR("dma_workspace_provision: exception while provisioning SDMA");
        return -1;
    }
}

inline int release(void *handle) {
    if (!handle) return 0;
    auto *owner = static_cast<SdmaWorkspaceOwner *>(handle);
    if (owner->reclamation_unconfirmed) return COMM_RECLAMATION_UNCONFIRMED;
    owner->reclamation_unconfirmed = true;
    try {
        void *workspace_addr = owner->allocation;
        pto::comm::DestroyWorkspace(&owner->workspace);
        if (workspace_addr != nullptr && aclrtFree(workspace_addr) != ACL_SUCCESS) {
            LOG_WARN("dma_workspace_release: workspace aclrtFree failed");
            return COMM_RECLAMATION_UNCONFIRMED;
        }
        owner->allocation = nullptr;
        delete owner;
        return 0;
    } catch (...) {
        LOG_ERROR("dma_workspace_release: exception while releasing SDMA resources");
        return COMM_RECLAMATION_UNCONFIRMED;
    }
}

inline void abandon_after_reset(void *handle) {
    std::unique_ptr<SdmaWorkspaceOwner> owner(static_cast<SdmaWorkspaceOwner *>(handle));
    // The ISA abandon contract forgets the manager without destroying stale
    // streams. Its storage remains quarantined until process exit.
    if (owner) pto::comm::AbandonWorkspace(&owner->workspace);
}

inline CommWorkspace view(const void *handle) {
    const auto *owner = static_cast<const SdmaWorkspaceOwner *>(handle);
    if (!owner || owner->reclamation_unconfirmed) return {};
    return {reinterpret_cast<uint64_t>(owner->workspace.addr), owner->workspace.bytes};
}

}  // namespace sdma_workspace_onboard
