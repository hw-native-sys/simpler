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

#include <pto/pto-inst.hpp>

#include "async_kernel_api.h"
#include "backend/sdma/sdma_completion_kernel.h"
#include "platform_comm/comm_context.h"
#include "tensor.h"

namespace {

using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
using GlobalData = pto::GlobalTensor<float, Shape, Stride>;

inline __aicore__ GlobalData global_data(__gm__ float *ptr, uint32_t elems) {
    return GlobalData(ptr, Shape(1, 1, 1, 1, elems), Stride(elems, elems, elems, elems, 1));
}

inline __aicore__ __gm__ float *tensor_data(__gm__ Tensor *tensor) {
    return reinterpret_cast<__gm__ float *>(tensor->buffer.addr) + tensor->start_offset;
}

}  // namespace

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    auto *input_tensor = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *out_tensor = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *comm = reinterpret_cast<__gm__ CommContext *>(args[2]);
    const uint32_t elems = static_cast<uint32_t>(args[3]);
    const uint32_t repeats = static_cast<uint32_t>(args[4]);
    const uint32_t chunk = static_cast<uint32_t>(args[5]);
    const uint32_t offset = static_cast<uint32_t>(args[6]);
    const uint32_t lanes = static_cast<uint32_t>(args[7]);
    const uint32_t blocks = static_cast<uint32_t>(args[8]);
    AsyncCtx ctx = get_async_ctx(args);
    if (!async_ctx_is_deferred(ctx) || comm == nullptr || comm->rankNum != 2 || comm->rankId >= 2 ||
        comm_workspace<CommWorkspaceKind::SDMA>(*comm).addr == 0 || elems == 0 || repeats == 0 || chunk == 0 ||
        repeats > elems / chunk) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        pto2::detail::defer_flush(ctx);
        return;
    }
    const uint32_t peer = (comm->rankId + 1) % comm->rankNum;
    auto *local = tensor_data(input_tensor);
    const uint64_t window_offset = reinterpret_cast<uint64_t>(local) - comm->windowsIn[comm->rankId];
    auto *remote = reinterpret_cast<__gm__ float *>(comm->windowsIn[peer] + window_offset);
    auto *out = tensor_data(out_tensor);
    auto *workspace = reinterpret_cast<__gm__ uint8_t *>(comm_workspace<CommWorkspaceKind::SDMA>(*comm).addr);
    const uint32_t lane = lanes >= 2 ? static_cast<uint32_t>(get_sub_block_id(args)) : 0;
    const uint32_t base =
        blocks > 1 ? static_cast<uint32_t>(get_block_idx(args)) * repeats * chunk : offset + lane * repeats * chunk;

    using Scratch = pto::Tile<pto::TileType::Vec, uint8_t, 1, SDMA_SCRATCH_ALIGNMENT>;
    Scratch scratch;
    pto::TASSIGN(scratch, SDMA_SCRATCH_ALIGNMENT);

    for (uint32_t i = 0; i < repeats; ++i) {
        const uint32_t at = base + i * chunk;
        const bool ok = send_request_entry(
            ctx, SdmaTget(global_data(out + at, chunk), global_data(remote + at, chunk), scratch, workspace)
        );
        if (!ok) {
            pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
            break;
        }
    }
    pto2::detail::defer_flush(ctx);
}
