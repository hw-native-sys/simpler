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
#include <type_traits>

#if !defined(__CPU_SIM)
#include <pto/comm/async_common/async_event_impl.hpp>
#if defined(PTO_URMA_SUPPORTED)
#include <pto/comm/async/urma/urma_async_intrin.hpp>
#include <pto/comm/pto_comm_inst.hpp>
#endif
#endif
#include <pto/comm/async/urma/urma_types.hpp>

#include "platform_comm/comm_context.h"

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif

#if defined(__CPU_SIM)
namespace pto {

struct GlobalTensorDim {
    static constexpr int DIM_0 = 0;
    static constexpr int DIM_1 = 1;
    static constexpr int DIM_2 = 2;
    static constexpr int DIM_3 = 3;
    static constexpr int DIM_4 = 4;
};

enum class Layout : uint8_t {
    ND = 0,
    DN = 1,
};

namespace comm {
struct AsyncSession;
enum class DmaEngine : uint8_t {
    SDMA = 0,
    URMA = 1,
};
}  // namespace comm

}  // namespace pto
#endif

enum class UrmaOp : uint8_t {
    TGET = 0,
    TPUT = 1,
};

template <typename DstTensor, typename SrcTensor>
struct UrmaRequestDescriptor {
    UrmaOp op;
    DstTensor dst;
    SrcTensor src;
    __gm__ uint8_t *workspace;
    uint32_t remote_rank;
    const __gm__ CommWorkspace *domain{};
};

#if defined(PTO_URMA_SUPPORTED)
// The remote descriptor identifies the peer. The local segment is a source for
// Gather PUT and a destination for Scatter GET.
template <typename Remote, typename Local>
struct UrmaSegmentedRequest {
    __gm__ const Remote *remote;
    uint32_t remote_count;
    __gm__ const Local *local;
    uint32_t local_count;
};
#endif

template <typename DstTensor, typename SrcTensor>
inline __aicore__ UrmaRequestDescriptor<DstTensor, SrcTensor>
UrmaTget(const DstTensor &dst, const SrcTensor &src, __gm__ uint8_t *workspace, uint32_t src_rank) {
    return UrmaRequestDescriptor<DstTensor, SrcTensor>{UrmaOp::TGET, dst, src, workspace, src_rank};
}

template <typename DstTensor, typename SrcTensor>
inline __aicore__ auto
UrmaTget(const DstTensor &dst, const SrcTensor &src, const __gm__ CommWorkspace &urma, uint32_t src_rank) {
    auto *root = reinterpret_cast<__gm__ uint8_t *>(urma.addr);
    return UrmaRequestDescriptor<DstTensor, SrcTensor>{UrmaOp::TGET, dst, src, root, src_rank, &urma};
}

#if defined(PTO_URMA_SUPPORTED)
inline __aicore__ auto UrmaTget(
    __gm__ const pto::comm::ScatterSegment *segments, uint32_t segment_count,
    __gm__ const pto::comm::ScatterSource *sources, uint32_t source_count
) {
    return UrmaSegmentedRequest<pto::comm::ScatterSource, pto::comm::ScatterSegment>{
        sources, source_count, segments, segment_count
    };
}
#endif

template <typename DstTensor, typename SrcTensor>
inline __aicore__ UrmaRequestDescriptor<DstTensor, SrcTensor>
UrmaTput(const DstTensor &dst, const SrcTensor &src, __gm__ uint8_t *workspace, uint32_t dest_rank) {
    return UrmaRequestDescriptor<DstTensor, SrcTensor>{UrmaOp::TPUT, dst, src, workspace, dest_rank};
}

template <typename DstTensor, typename SrcTensor>
inline __aicore__ auto
UrmaTput(const DstTensor &dst, const SrcTensor &src, const __gm__ CommWorkspace &urma, uint32_t dest_rank) {
    auto *root = reinterpret_cast<__gm__ uint8_t *>(urma.addr);
    return UrmaRequestDescriptor<DstTensor, SrcTensor>{UrmaOp::TPUT, dst, src, root, dest_rank, &urma};
}

#if defined(PTO_URMA_SUPPORTED)
inline __aicore__ auto UrmaTput(
    __gm__ const pto::comm::GatherDestination *destinations, uint32_t destination_count,
    __gm__ const pto::comm::GatherSegment *segments, uint32_t segment_count
) {
    return UrmaSegmentedRequest<pto::comm::GatherDestination, pto::comm::GatherSegment>{
        destinations, destination_count, segments, segment_count
    };
}
#endif

namespace simpler::urma {

enum class RequestError : uint8_t { INVALID, REGISTRATION_FAILED };

struct CompletionTarget {
    __gm__ uint8_t *workspace;
    uint32_t queue_row;
    uint32_t target_bb;
    uint32_t target_cqe;
};

template <typename Runtime, typename Event, typename Session>
inline __aicore__ bool register_urma_async_event(
    Runtime &runtime, const Event &event, const Session &session, __gm__ uint8_t *workspace, uint32_t peer
);

using pto::comm::urma::UrmaCqCtx;
using pto::comm::urma::UrmaInfo;
using pto::comm::urma::UrmaLayout;
using pto::comm::urma::UrmaWQCtx;

inline __aicore__ uint64_t peer_mr_base_addr(__gm__ uint8_t *workspace, uint32_t peer) {
#if defined(__CPU_SIM)
    (void)workspace;
    (void)peer;
    return 0;
#elif defined(PTO_URMA_SUPPORTED)
    return pto::comm::urma::UrmaPeerMrBaseAddr(workspace, peer);
#else
    (void)workspace;
    (void)peer;
    return 0;
#endif
}

template <typename T>
inline __aicore__ __gm__ T *peer_mr_ptr(__gm__ uint8_t *workspace, uint32_t peer, uint64_t local_offset) {
    return reinterpret_cast<__gm__ T *>(peer_mr_base_addr(workspace, peer) + local_offset);
}

template <typename TensorT>
inline __aicore__ uint64_t tensor_element_count(TensorT &tensor) {
    return static_cast<uint64_t>(tensor.GetShape(pto::GlobalTensorDim::DIM_0)) *
           static_cast<uint64_t>(tensor.GetShape(pto::GlobalTensorDim::DIM_1)) *
           static_cast<uint64_t>(tensor.GetShape(pto::GlobalTensorDim::DIM_2)) *
           static_cast<uint64_t>(tensor.GetShape(pto::GlobalTensorDim::DIM_3)) *
           static_cast<uint64_t>(tensor.GetShape(pto::GlobalTensorDim::DIM_4));
}

inline __aicore__ uint64_t chunk_count(uint64_t total_bytes) {
    return total_bytes == 0 ? 0 : 1 + (total_bytes - 1) / pto::comm::urma::kUrmaMaxWqeTransferBytes;
}

template <typename TensorT>
inline __aicore__ bool is_flat_contiguous_1d(TensorT &tensor) {
    const int64_t shp0 = tensor.GetShape(pto::GlobalTensorDim::DIM_0);
    const int64_t shp1 = tensor.GetShape(pto::GlobalTensorDim::DIM_1);
    const int64_t shp2 = tensor.GetShape(pto::GlobalTensorDim::DIM_2);
    const int64_t shp3 = tensor.GetShape(pto::GlobalTensorDim::DIM_3);
    const int64_t shp4 = tensor.GetShape(pto::GlobalTensorDim::DIM_4);

    const int64_t step0 = tensor.GetStride(pto::GlobalTensorDim::DIM_0);
    const int64_t step1 = tensor.GetStride(pto::GlobalTensorDim::DIM_1);
    const int64_t step2 = tensor.GetStride(pto::GlobalTensorDim::DIM_2);
    const int64_t step3 = tensor.GetStride(pto::GlobalTensorDim::DIM_3);
    const int64_t step4 = tensor.GetStride(pto::GlobalTensorDim::DIM_4);

    const bool packed_layout = (step4 == 1) && (step3 == shp4) && (step2 == shp3 * step3) && (step1 == shp2 * step2) &&
                               (step0 == shp1 * step1);
    const bool one_dim_logical = (shp0 == 1 && shp1 == 1 && shp2 == 1 && shp3 == 1);
    return packed_layout && one_dim_logical;
}

#if defined(PTO_URMA_SUPPORTED)
// Only vector cores own URMA queues. The ISA builder is also available when compiling for a cube core.
inline __aicore__ bool can_access_submission_workspace([[maybe_unused]] __gm__ uint8_t *workspace) {
#if defined(__DAV_CUBE__)
    return false;
#else
    return workspace != nullptr;
#endif
}

inline __aicore__ bool valid_domain_workspace(const __gm__ CommWorkspace &urma) {
    if (!can_access_submission_workspace(reinterpret_cast<__gm__ uint8_t *>(urma.addr)) ||
        urma.addr % pto::comm::urma::kCacheLineSize != 0 || urma.size < sizeof(UrmaInfo)) {
        return false;
    }
    auto *info = reinterpret_cast<__gm__ const UrmaInfo *>(urma.addr);
    return info->gatherRuntimeBase != 0 && info->gatherRuntimeStride != 0;
}

template <typename TensorT>
inline __aicore__ auto make_tensor_slice(TensorT &tensor, uint64_t elem_offset, uint64_t elem_count) {
    using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
    using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
    using Slice = pto::GlobalTensor<typename TensorT::RawDType, Shape, Stride>;
    return Slice(
        tensor.data() + elem_offset, Shape(1, 1, 1, 1, elem_count),
        Stride(elem_count, elem_count, elem_count, elem_count, 1)
    );
}
#endif

}  // namespace simpler::urma

#include "platform_comm/async/backends/urma/submit.h"
