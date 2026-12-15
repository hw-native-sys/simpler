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

#include "backend/rdma/rdma_completion_kernel.h"

namespace simpler::rdma {

// The caller owns scratch and the session's lifetime. Completion state belongs
// to the AsyncCtx passed separately to send_request_entry.
template <typename Scratch>
inline __aicore__ pto::comm::AsyncSession make_session(
    __gm__ uint8_t *workspace, uint32_t local_rank, Scratch &scratch, uint32_t sync_id = 0, uint32_t qp_index = 0
) {
    pto::comm::AsyncSession session{};
    session.valid = pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
        scratch, workspace, local_rank, session, sync_id, qp_index
    );
    return session;
}

}  // namespace simpler::rdma
