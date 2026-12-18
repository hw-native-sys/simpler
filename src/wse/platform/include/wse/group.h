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
#include "intrinsic.h"
#include "wse/dma.h"
#include "wse/group_types.h"
#include <stdexcept>
// IDs [0, WSE_GROUP_COUNT) share one namespace within one physical Device.
#define WSE_GROUP_COUNT 8
namespace wse {
namespace detail {
struct CollectiveAccess;
}
class Group {
public:
    uint32_t id() const { return id_; }
    uint32_t rank() const { return port().rank(port().context, task(), id_, get_core_id(), get_pe_id()); }
    uint32_t size() const { return port().size(port().context, task(), id_); }
    GroupMember member(uint32_t rank) const { return port().member(port().context, task(), id_, rank); }
    // Convert an existing local pointer to a byte offset. The collective checks the full range.
    DmaAddr address(const void *ptr) const {
        const auto self = member(rank());
        const auto &dma = dma_port(args_);
        if (!dma.sram_window) throw std::logic_error("DMA SRAM lookup unavailable");
        const auto window = dma.sram_window(dma.engine, self.device_id, self.core_id);
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        if (addr < window.base || addr - window.base >= window.bytes)
            throw std::out_of_range("address outside local SRAM");
        return {addr - window.base};
    }
    void sync() const {
        // Finish this PE's work before announcing arrival. A collective worker
        // uses the raw port for internal barriers and never joins itself.
        auto *work = pending();
        if (work && work->drain) work->drain(work->state, id_);
        port().sync(port().context, task(), id_, get_core_id(), get_pe_id());
    }

private:
    friend struct detail::CollectiveAccess;
    CollectiveWork *pending() const {
        return reinterpret_cast<const LocalContext *>(args_[SPMD_LOCAL_CONTEXT_INDEX])->collective;
    }
    friend Group init_group(const int64_t *, uint32_t);
    Group(const int64_t *args, uint32_t id) :
        args_(args),
        id_(id) {}
    const GroupPort &port() const {
        const auto *global = reinterpret_cast<const GlobalContext *>(args_[SPMD_GLOBAL_CONTEXT_INDEX]);
        if (!global || !global->groups.context) throw std::logic_error("WSE group service is not bound");
        return global->groups;
    }
    uint64_t task() const { return reinterpret_cast<const LocalContext *>(args_[SPMD_LOCAL_CONTEXT_INDEX])->task_ref; }
    const int64_t *args_;
    uint32_t id_;
};
class BlockGroup {
public:
    uint32_t rank() const { return port_.rank; }
    uint32_t size() const { return port_.size; }
    void sync() const { port_.sync(port_.context, port_.rank); }

private:
    friend BlockGroup init_block_group(const int64_t *);
    explicit BlockGroup(BlockGroupPort port) :
        port_(port) {}
    BlockGroupPort port_;
};
inline Group init_group(const int64_t *args, uint32_t group_id) {
    if (!args || group_id >= WSE_GROUP_COUNT || get_core_id() < 0)
        throw std::invalid_argument("WSE group ID must be in [0,8) on an active PE");
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    if (!local || !(local->group_mask & (1u << group_id)))
        throw std::invalid_argument("WSE group is not bound to this kernel invocation");
    Group group(args, group_id);
    (void)group.rank();
    return group;
}
inline BlockGroup init_block_group(const int64_t *args) {
    if (!args || get_core_id() < 0) throw std::invalid_argument("WSE block group requires an active PE");
    const auto *local = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX]);
    if (!local || !local->block_group.context || !local->block_group.sync)
        throw std::invalid_argument("WSE block group is not bound");
    return BlockGroup(local->block_group);
}
}  // namespace wse
