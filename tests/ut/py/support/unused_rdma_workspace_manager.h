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

#include <stdexcept>

#include "acl/acl.h"
#include "pto/comm/async/rdma/backends/hns_1825/hns_1825_types.hpp"
#include "pto/comm/async/rdma/rdma_workspace_config.hpp"
#include "pto/comm/async/rdma/rdma_workspace_types.hpp"

namespace pto::comm::rdma {
enum class WorkspaceInitResult { DISABLED, READY, ERROR };

class RdmaWorkspaceManager {
public:
    static WorkspaceInitResult Preflight() { throw std::logic_error("RDMA is outside this lifecycle fixture"); }
    static aclError GetWorkspaceSize(uint32_t, uint64_t *, uint32_t) {
        throw std::logic_error("RDMA is outside this lifecycle fixture");
    }
    WorkspaceInitResult Init(const WorkspaceConfig &, void *, uint64_t) {
        throw std::logic_error("RDMA is outside this lifecycle fixture");
    }
    void SetTraceId(uint32_t) {}
    void *GetWorkspaceAddr() const { return nullptr; }
    uint64_t GetWorkspaceSize() const { return 0; }
};
}  // namespace pto::comm::rdma
