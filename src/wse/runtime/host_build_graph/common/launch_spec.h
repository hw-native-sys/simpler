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
#include <type_traits>
#include <utility>
#include <vector>
#include "wse/chip_arg_limits.h"
#include "wse/collective_group.h"
#include "wse/group_types.h"
#include "host_build_graph/host/orch_ops.h"
#include "kernel_mode.h"

struct WseBlockPlacement {
    WseBlockPlacement(uint32_t core, std::vector<uint32_t> pes = {}) :
        core_id(core),
        thread_pes(std::move(pes)) {}

    uint32_t core_id;
    // MULTI_THREAD: an empty PE list uses local PEs [0, launch.thread_num).
    // SINGLE_THREAD: the PE list must be empty.
    std::vector<uint32_t> thread_pes;
};

// Argument references are borrowed for submit only; the runtime captures an owned copy.
struct WseLaunchSpec {
    uint32_t thread_num{1};
    // Exactly one entry per Block, indexed by block_id.
    std::vector<WseBlockPlacement> placement;
    // Ordinary Blocks wait for DATA_DRIVEN inputs in their own argument list.
    // Shared arguments and sync-start launches use a single set of waits.
    std::vector<const CoreTaskArgs *> block_args;
    std::vector<uint32_t> group_ids;
    // Expose only named remote SRAM windows. No synchronization slots are allocated.
    std::vector<wse::CollectiveMember> collective_peers;
    WseKernelMode mode{WseKernelMode::MULTI_THREAD};
};

// A managed SRAM root can become readable before its writer retires.
enum class DepMode : uint8_t { AUTO, DATA_DRIVEN };

enum class WseCommMethod : uint32_t { AUTO, LOCAL_COPY, WRITE_WITH_NOTIFY };

// Byte strides between successive rows. A zero width selects the entire contiguous view.
struct WseCommSpec {
    uint64_t rows{1}, row_bytes{0}, src_pitch{0}, dst_pitch{0};
    WseCommMethod method{WseCommMethod::AUTO};
    uint32_t pe{0};
    // Explicitly continue a transfer into the same slot in this unrolled HBG.
    TaskId previous_round{TaskId::invalid()};
};

// One sending PE per Block. Moves identify disjoint contributions to a
// declared destination view. Output indices are private to this submission.
struct WseCommTaskSpec {
    using Tensor = simpler::hbg::Tensor;
    struct Move {
        Tensor src, dst;
        uint32_t output;
        WseCommSpec layout;
    };
    struct Block {
        uint32_t core, pe;
        std::vector<Move> moves;
    };
    std::vector<Block> blocks;
    std::vector<Tensor> outputs;
    std::vector<TaskId> after;

    uint32_t output(const Tensor &dst) {
        outputs.push_back(dst);
        return static_cast<uint32_t>(outputs.size() - 1);
    }
    uint32_t block(uint32_t core, uint32_t pe = 0) {
        blocks.push_back({core, pe, {}});
        return static_cast<uint32_t>(blocks.size() - 1);
    }
    void copy(uint32_t sender, const Tensor &src, const Tensor &dst, uint32_t out, const WseCommSpec &layout = {}) {
        blocks.at(sender).moves.push_back({src, dst, out, layout});
    }
};

static_assert(std::is_same_v<EntryArgLimits, wse::ChipArgLimits>, "WSE orchestration must use the WSE entry layout");

struct WseOrchOps : OrchOps {
    uint32_t device_id;
    void *launch_state;
    uint64_t (*kernel_sync_address)(OrchContext *, uint32_t, uint64_t, uint32_t);
    void (*define_group)(OrchContext *, uint32_t, std::vector<wse::GroupEndpoint>);
    TaskOutputTensors (*submit_wse)(OrchContext *, int32_t, const CoreTaskArgs &, const WseLaunchSpec &);
    simpler::hbg::Tensor (*global_tensor)(OrchContext *, uint32_t, uint64_t, const uint32_t *, uint32_t, DataType);
    const std::vector<wse::SramAllocation> *sram{};  // Borrowed for the Host orchestration call.
    void (*bind_sram)(OrchContext *, int32_t);
    simpler::hbg::Tensor (*tensor)(OrchContext *, uint32_t, const TensorCreateInfo &, DepMode);
    TaskOutputTensors (*submit_comm)(OrchContext *, const CoreTaskArgs &, const WseCommSpec &);
    TaskOutputTensors (*submit_collective)(OrchContext *, const WseCommTaskSpec &);
};
