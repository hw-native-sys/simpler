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
#include <utility>
#include <stdexcept>
#include <vector>
#include "wse/group_types.h"
#include "host_build_graph/host/orch_ops.h"

struct WseBlockPlacement {
    WseBlockPlacement(uint32_t core, std::vector<uint32_t> pes = {}) :
        core_id(core),
        thread_pes(std::move(pes)) {}

    uint32_t core_id;
    // An empty PE list uses local PEs [0, launch.thread_num).
    std::vector<uint32_t> thread_pes;
};

// A task may deliver several independently readable ranges on one receiver.
struct WseArrivalRef {
    TaskId task;
    uint32_t arrival;
};

// Argument references are borrowed for submit only; the runtime captures an owned copy.
struct WseLaunchSpec {
    uint32_t thread_num{1};
    // Exactly one entry per Block, indexed by block_id.
    std::vector<WseBlockPlacement> placement;
    std::vector<const CoreTaskArgs *> block_args;
    std::vector<uint32_t> group_ids;
    std::vector<WseArrivalRef> arrivals;
};

enum class WseCommMethod : uint32_t { AUTO, LOCAL_COPY, WRITE_WITH_NOTIFY };

// Byte strides between successive rows. A zero width selects the entire contiguous view.
struct WseCommSpec {
    uint64_t rows{1}, row_bytes{0}, src_pitch{0}, dst_pitch{0};
    WseCommMethod method{WseCommMethod::AUTO};
    uint32_t pe{0};
    // Explicitly continue a transfer into the same slot in this unrolled HBG.
    TaskId previous_round{TaskId::invalid()};
};

// Sources and destinations are captured by value, including temporary views.
// The sender Block selects the issuing PE. A move uses the byte layout and
// method from WseCommSpec. The Host assigns counter rounds to arrival groups.
struct WseCommTaskSpec {
    using Tensor = simpler::hbg::Tensor;
    struct Move {
        Tensor src, dst;
        uint32_t arrival;
        WseCommSpec layout;
    };
    struct Block {
        uint32_t core, pe;
        std::vector<Move> moves;
        std::vector<TaskId> after;
        std::vector<WseArrivalRef> arrivals;
    };
    std::vector<Block> blocks;
    std::vector<std::vector<Tensor>> outputs;
    std::vector<TaskId> after;
    std::vector<WseArrivalRef> arrivals;

    uint32_t arrival(const Tensor &dst) { return arrival(std::vector<Tensor>{dst}); }
    uint32_t arrival(std::vector<Tensor> views) {
        outputs.push_back(std::move(views));
        return static_cast<uint32_t>(outputs.size() - 1);
    }
    uint32_t block(uint32_t core, uint32_t pe = 0) {
        blocks.push_back({core, pe, {}, {}, {}});
        return static_cast<uint32_t>(blocks.size() - 1);
    }
    void
    copy(uint32_t block_id, const Tensor &src, const Tensor &dst, uint32_t condition, const WseCommSpec &layout = {}) {
        blocks.at(block_id).moves.push_back({src, dst, condition, layout});
    }
};

struct WseCommResult {
    TaskId task{TaskId::invalid()};
    uint32_t count{};
    TaskId task_id() const { return task; }
    WseArrivalRef arrived(uint32_t index) const {
        if (!task.is_valid() || index >= count) throw std::out_of_range("invalid WSE arrival reference");
        return {task, index};
    }
};

// Bump for changes to the WSE callbacks or their argument layouts, even at unchanged size.
inline constexpr uint32_t WSE_ORCH_ABI_VERSION = 3;
using WseOrchCheckAbi = bool (*)(uint32_t version, uint32_t bytes);

struct WseOrchOps : OrchOps {
    uint32_t device_id;
    void *launch_state;
    uint64_t (*kernel_sync_address)(OrchContext *, uint32_t, uint64_t, uint32_t);
    void (*define_group)(OrchContext *, uint32_t, std::vector<wse::GroupEndpoint>);
    TaskOutputTensors (*submit_wse)(OrchContext *, int32_t, const CoreTaskArgs &, const WseLaunchSpec &);
    simpler::hbg::Tensor (*global_tensor)(OrchContext *, uint32_t, uint64_t, const uint32_t *, uint32_t, DataType);
    const std::vector<wse::SramAllocation> *sram{};  // Borrowed for the Host orchestration call.
    void (*bind_sram)(OrchContext *, int32_t);
    simpler::hbg::Tensor (*tensor)(OrchContext *, uint32_t, const TensorCreateInfo &);
    WseCommResult (*submit_collective)(OrchContext *, const WseCommTaskSpec &);
    uint32_t (*sram_owner)(OrchContext *, const simpler::hbg::Tensor &);
    TaskOutputTensors (*submit_comm)(OrchContext *, const CoreTaskArgs &, const WseCommSpec &);
};
