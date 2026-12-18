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

#include <stdint.h>

#include "common/qualifier.h"
#include "task_interface/data_type.h"

enum class RdmaOp : uint8_t {
    TGET = 0,
    TPUT = 1,
};

// Ranks are relative to the domain that owns the workspace.
template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
struct RdmaRequestDescriptor {
    RdmaOp op;
    DstTensor dst;
    SrcTensor src;
    ScratchTileT scratch;
    __gm__ uint8_t *workspace;
    uint32_t peer_rank;
    uint32_t local_rank;
    uint32_t sync_id;
};

template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline PTO_DEVICE_FUNC RdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> RdmaTget(
    const DstTensor &dst, const SrcTensor &src, const ScratchTileT &scratch, __gm__ uint8_t *workspace,
    uint32_t peer_rank, uint32_t local_rank, uint32_t sync_id = 0
) {
    return {RdmaOp::TGET, dst, src, scratch, workspace, peer_rank, local_rank, sync_id};
}

template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline PTO_DEVICE_FUNC RdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> RdmaTput(
    const DstTensor &dst, const SrcTensor &src, const ScratchTileT &scratch, __gm__ uint8_t *workspace,
    uint32_t peer_rank, uint32_t local_rank, uint32_t sync_id = 0
) {
    return {RdmaOp::TPUT, dst, src, scratch, workspace, peer_rank, local_rank, sync_id};
}
