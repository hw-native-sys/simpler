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

#include <cstdint>

#ifndef __gm__
#define __gm__
#endif
#if !defined(__aicore__) && !defined(__CPU_SIM)
#define __aicore__ __attribute__((cce_aicore))
#endif
#ifdef MEMORY_BASE
#undef MEMORY_BASE
#endif
#ifndef REGISTER_BASE
#define REGISTER_BASE
#endif

#include <pto/pto-inst.hpp>

#include "backend/rdma/rdma_completion_kernel.h"
#include "platform_comm/async/backends/rdma/peer_tensor.h"
#include "platform_comm/comm_context.h"
#include "tensor.h"

namespace {

using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
using FloatTensor = pto::GlobalTensor<float, Shape, Stride>;

inline __aicore__ FloatTensor tensor_view(__gm__ Tensor *tensor) {
    auto *data = reinterpret_cast<__gm__ float *>(tensor->buffer.addr) + tensor->start_offset;
    const uint32_t count = tensor->shapes[0];
    return FloatTensor(data, Shape(1, 1, 1, 1, count), Stride(count, count, count, count, 1));
}

}  // namespace

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    auto *context = reinterpret_cast<__gm__ CommContext *>(args[4]);
    AsyncCtx async = get_async_ctx(args);
    if (context == nullptr) {
        simpler::rdma::fail_request(async);
        return;
    }
    auto *workspace = reinterpret_cast<__gm__ uint8_t *>(comm_workspace<CommWorkspaceKind::RDMA>(*context).addr);
    const uint32_t peer = args[5];
    const uint32_t local = context->rankId;
    auto put_src = tensor_view(reinterpret_cast<__gm__ Tensor *>(args[0]));
    auto put_dst = RdmaPeerTensor(tensor_view(reinterpret_cast<__gm__ Tensor *>(args[1])), workspace, peer, local);
    auto get_src = RdmaPeerTensor(tensor_view(reinterpret_cast<__gm__ Tensor *>(args[2])), workspace, peer, local);
    auto get_dst = tensor_view(reinterpret_cast<__gm__ Tensor *>(args[3]));

    pto::Tile<pto::TileType::Vec, uint8_t, 1, pto::comm::rdma::kRdmaScratchBytes> scratch;
    pto::TASSIGN(scratch, 0x100);
    if (!send_request_entry(async, RdmaTput(put_dst, put_src, scratch, workspace, peer, local)) ||
        !send_request_entry(async, RdmaTget(get_dst, get_src, scratch, workspace, peer, local))) {
        simpler::rdma::fail_request(async);
    }
}
