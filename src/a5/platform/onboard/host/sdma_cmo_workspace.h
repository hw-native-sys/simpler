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

#include <cstdint>
#include <vector>
#include <acl/acl.h>

class SdmaCmoWorkspaceManager {
public:
    SdmaCmoWorkspaceManager() = default;
    ~SdmaCmoWorkspaceManager();
    SdmaCmoWorkspaceManager(const SdmaCmoWorkspaceManager &) = delete;
    SdmaCmoWorkspaceManager &operator=(const SdmaCmoWorkspaceManager &) = delete;
    int init(int32_t stream_sync_timeout_ms) noexcept;
    bool finalize();
    bool reclamation_unconfirmed() const { return reclamation_unconfirmed_; }
    uint64_t address() const { return reinterpret_cast<uint64_t>(workspace_); }
    uint32_t channel_count() const { return static_cast<uint32_t>(streams_.size()); }

private:
    int synchronize_query(int32_t timeout_ms);
    bool release_query();
    std::vector<aclrtStream> streams_;
    aclrtStream query_ = nullptr;
    void *storage_ = nullptr;
    void *workspace_ = nullptr;
    void *staging_ = nullptr;
    void *scratch_ = nullptr;
    void *runtime_ = nullptr;
    void *opapi_ = nullptr;
    bool reclamation_unconfirmed_ = false;
};
