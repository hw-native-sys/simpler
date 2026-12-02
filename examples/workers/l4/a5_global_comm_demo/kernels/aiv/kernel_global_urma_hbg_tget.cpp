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
#ifndef __aicore__
#define __aicore__ [aicore]
#endif

#ifdef MEMORY_BASE
#undef MEMORY_BASE
#endif
#ifndef REGISTER_BASE
#define REGISTER_BASE
#endif

#include <pto/pto-inst.hpp>
#include <pto/comm/async_common/async_event_impl.hpp>
#include <pto/comm/pto_comm_inst.hpp>

#include "platform_comm/comm_context.h"
#include "tensor.h"

using namespace pto;

namespace {

constexpr int kElems = 128 * 128;

template <typename T>
static inline __aicore__ __gm__ T *tensor_data(__gm__ Tensor *tensor) {
    return reinterpret_cast<__gm__ T *>(tensor->buffer.addr) + tensor->start_offset;
}

}  // namespace

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    __gm__ Tensor *input_tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    __gm__ Tensor *out_tensor = reinterpret_cast<__gm__ Tensor *>(args[1]);
    __gm__ CommContext *comm_ctx = reinterpret_cast<__gm__ CommContext *>(args[2]);

    const uint64_t urma_addr = comm_ctx != nullptr ? comm_workspace<CommWorkspaceKind::URMA>(*comm_ctx).addr : 0;
    if (comm_ctx == nullptr || comm_ctx->rankNum < 2 || comm_ctx->rankId >= comm_ctx->rankNum || urma_addr == 0 ||
        comm_ctx->windowsIn[comm_ctx->rankId] == 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    __gm__ float *local_input = tensor_data<float>(input_tensor);
    __gm__ float *local_out = tensor_data<float>(out_tensor);
    const uint32_t peer_rank = (comm_ctx->rankId + 1u) % comm_ctx->rankNum;
    if (comm_ctx->windowsIn[peer_rank] != 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    auto *workspace = reinterpret_cast<__gm__ uint8_t *>(urma_addr);
    const uint64_t input_offset = reinterpret_cast<uint64_t>(local_input) - comm_ctx->windowsIn[comm_ctx->rankId];
    __gm__ float *remote_input =
        reinterpret_cast<__gm__ float *>(pto::comm::urma::UrmaPeerMrBaseAddr(workspace, peer_rank) + input_offset);

    using FlatShape = Shape<1, 1, 1, 1, kElems>;
    using FlatStride = pto::Stride<kElems, kElems, kElems, kElems, 1>;
    using GlobalData = GlobalTensor<float, FlatShape, FlatStride>;

    GlobalData remote_global(remote_input);
    GlobalData local_global(local_out);

    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(workspace, peer_rank, session)) {
        pipe_barrier(PIPE_ALL);
        return;
    }
    const pto::comm::AsyncEvent ev =
        pto::comm::TGET_ASYNC<pto::comm::DmaEngine::URMA>(local_global, remote_global, session, peer_rank);
    (void)ev.Wait(session);
    pipe_barrier(PIPE_ALL);
}
