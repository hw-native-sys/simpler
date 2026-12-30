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
#include "host_build_graph/host/orchestration/orchestration_base.h"
#include "host_build_graph/host/orchestration/calendar_graph_submit.h"
#include "launch_spec.h"
#include <stdexcept>

static inline TaskOutputTensors
rt_submit_wse_task(int32_t kernel_id, const CoreTaskArgs &args, const WseLaunchSpec &launch) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return {};
    return static_cast<const WseOrchOps *>(ctx->ops)->submit_wse(ctx, kernel_id, args, launch);
}
// Only the number of external tensors belongs to the orchestration. The Host
// binds all deployment-owned storage operands in one pass, independently of Core order.
static inline void rt_wse_bind_sram(int32_t external_tensors) {
    auto *ctx = current_orch_context();
    if (!ctx->ops->is_fatal(ctx)) static_cast<const WseOrchOps *>(ctx->ops)->bind_sram(ctx, external_tensors);
}

// Views derived from the returned logical root retain its identity until binding.
static inline simpler::hbg::Tensor
rt_wse_tensor(uint32_t core, const TensorCreateInfo &info, DepMode mode = DepMode::AUTO) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return {};
    return static_cast<const WseOrchOps *>(ctx->ops)->tensor(ctx, core, info, mode);
}

// The chip entry can read the view rank. A recorded Graph can only forward its parameters.
template <class Target>
inline void rt_wse_add_peer_tensor(Target &target, const ChipTaskArgs &args, int first) {
    if (first < 0 || first > args.scalar_count() - 2) throw std::out_of_range("invalid WSE peer Tensor index");
    const int ndims = args.scalar(first + 1) & 0xff;
    if (ndims < 1 || ndims > MAX_TENSOR_DIMS || first > args.scalar_count() - (2 + ndims))
        throw std::out_of_range("invalid WSE peer Tensor arguments");
    for (int i = 0; i < 2 + ndims; ++i)
        target.add_scalar(args.scalar(first + i));
}

// Keep peer views together at the end of the Graph parameters and inherit the entire sequence.
inline void rt_wse_forward_peer_args(CoreTaskArgs &task, const GraphTaskArgs &args, int first = 0) {
    if (first < 0 || first >= args.scalar_count()) throw std::out_of_range("invalid WSE peer Tensor index");
    for (int i = first; i < args.scalar_count(); ++i)
        task.add_scalar(args.scalar(i));
}

// One input and one destination view, plus optional control dependencies.
static inline TaskOutputTensors rt_submit_wse_comm_task(const CoreTaskArgs &args, const WseCommSpec &spec = {}) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return {};
    return static_cast<const WseOrchOps *>(ctx->ops)->submit_comm(ctx, args, spec);
}

// Resolve a contiguous GM range in the address space of the Device executing this orchestration.
static inline simpler::hbg::Tensor
rt_global_tensor(uint32_t domain_id, uint64_t byte_offset, const uint32_t *shape, uint32_t ndims, DataType dtype) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return {};
    return static_cast<const WseOrchOps *>(ctx->ops)->global_tensor(ctx, domain_id, byte_offset, shape, ndims, dtype);
}
// Bind only an aligned application synchronization word in this Device's native domain.
static inline uint64_t rt_wse_kernel_sync_address(uint32_t device, uint64_t byte_offset, uint32_t word_bytes = 4) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return 0;
    return static_cast<const WseOrchOps *>(ctx->ops)->kernel_sync_address(ctx, device, byte_offset, word_bytes);
}
static inline uint32_t rt_wse_device_id() {
    return static_cast<const WseOrchOps *>(current_orch_context()->ops)->device_id;
}
// The local Device's application windows precede peer mappings in physical Core order.
static inline wse::MemoryWindow rt_wse_local_sram(uint32_t core) {
    const auto *ops = static_cast<const WseOrchOps *>(current_orch_context()->ops);
    if (!ops->sram || core >= ops->sram->size()) throw std::out_of_range("Missing local SRAM window");
    const auto &window = ops->sram->at(core);
    if (window.device_id != ops->device_id || window.owner != core) throw std::out_of_range("Invalid local SRAM Core");
    return {window.base, window.bytes};
}
static inline void rt_define_wse_group(uint32_t id, const std::vector<wse::GroupMember> &members) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return;
    const auto *ops = static_cast<const WseOrchOps *>(ctx->ops);
    std::vector<wse::GroupEndpoint> endpoints;
    endpoints.reserve(members.size());
    for (const auto &member : members)
        endpoints.push_back({ops->device_id, member.core_id, member.pe_id});
    ops->define_group(ctx, id, std::move(endpoints));
}
// All participating Devices declare the same ordered physical endpoints.
static inline void rt_define_wse_domain_group(uint32_t id, std::vector<wse::GroupEndpoint> members) {
    auto *ctx = current_orch_context();
    if (ctx->ops->is_fatal(ctx)) return;
    static_cast<const WseOrchOps *>(ctx->ops)->define_group(ctx, id, std::move(members));
}
static inline int32_t rt_available_core_count() { return rt_available_cluster_count(); }

#include "arg_with_deps.h"  // NOLINT(build/include_subdir)
