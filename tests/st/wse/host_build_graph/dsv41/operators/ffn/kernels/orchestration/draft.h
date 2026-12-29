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
#include <vector>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "draft_layout.h"

namespace dsv41::draft_moe {
using Cores = std::array<unsigned, Ranks>;
using Shards = std::array<Tensor, Ranks>;
constexpr unsigned up_bytes(unsigned r) {
    return r < LocalUp ? 2 * 96 * (2560 + 160) : r < UpRanks ? 2 * 64 * (5120 + 160) : 64;
}
constexpr unsigned DownBytes = 64 * (1152 + 72 + 2304 + 72);
constexpr unsigned GateBytes = 64 * Experts * 2;
constexpr unsigned BiasBytes = Experts * sizeof(float);
constexpr unsigned SelectedBytes = Tokens * sizeof(Selection);

inline void validate(
    const Cores &cores, const Shards &post_z, const Shards &xffn, const Shards &ffn_coeff, const Shards &gate_w,
    const Shards &bias, const Shards &external, const Shards &up_w, const Shards &down_w, const Shards &remote,
    const Shards &remote_ids, const Shards &selected, const Shards &dispatch, const Shards &packed,
    const Shards &hidden, const Shards &down, const Shards &x, const Shards &pre_mix, const Shards &gate_workspace,
    const Shards &ffn_workspace, unsigned local, unsigned requests
) {
    if (local >= Experts || requests > Tokens - Valid)
        throw std::invalid_argument("Draft MoE EP rank or request capacity");
    std::array<bool, PhysicalCoreCount> seen{};
    GateTables gate{};
    FfnTables ffn{};
    for (unsigned r = 0; r < Ranks; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid Draft MoE placement");
        seen[core] = true;
        gate.group.members[r] = {rt_wse_device_id(), core};
        const auto window = rt_wse_local_sram(core);
        std::array<std::pair<uint64_t, uint64_t>, 19> spans{};
        unsigned count = 0;
        auto check = [&](const Tensor &v, unsigned size, bool workspace = false) {
            const auto address = v.buffer.addr + v.start_offset;
            if (v.ndims != 1 || v.dtype != DataType::UINT8 || !v.is_contiguous ||
                v.address_space != decltype(v.address_space)::DEVICE || address < v.buffer.addr ||
                (!workspace && v.nbytes() != size))
                throw std::invalid_argument("invalid Draft MoE tensor");
            const auto offset = orchestration::frame_offset(window.base, window.bytes, address, v.nbytes(), size, 64);
            const auto end = offset + v.nbytes();
            for (unsigned i = 0; i < count; ++i)
                if (offset < spans[i].second && spans[i].first < end)
                    throw std::invalid_argument("overlapping Draft MoE tensors");
            spans[count++] = {offset, end};
            return offset;
        };
        check(post_z[r], 4 * XBytes);
        const auto input = check(xffn[r], XBytes);
        check(ffn_coeff[r], Tokens * 24 * sizeof(float));
        check(gate_w[r], GateBytes);
        check(bias[r], BiasBytes);
        check(external[r], 5280);
        check(up_w[r], up_bytes(r));
        check(down_w[r], DownBytes);
        check(remote[r], TopK * XBytes);
        check(remote_ids[r], Tokens * TopK * sizeof(int32_t));
        const auto choices = check(selected[r], SelectedBytes);
        check(dispatch[r], sizeof(Dispatch));
        check(packed[r], r < UpRanks ? Tokens * 5280 : 64);
        check(hidden[r], 2 * HiddenBytes);
        check(down[r], 2 * XBytes);
        check(x[r], 4 * XBytes);
        check(pre_mix[r], Tokens * 4 * sizeof(float));
        const auto g = check(gate_workspace[r], sizeof(GateWorkspace), true);
        const auto f = check(ffn_workspace[r], sizeof(FfnWorkspace), true);
        auto buffer = [&](uint32_t src, uint32_t size, uint32_t dst, uint32_t length, uint32_t notify, auto req) {
            wse::CollectiveBuffer b{
                src,
                size,
                dst,
                length,
                req.scratch_bytes ? static_cast<uint32_t>(g + offsetof(GateWorkspace, scratch)) : 0u,
                req.scratch_bytes,
                notify,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b, window.bytes, false))
                throw std::invalid_argument("Draft MoE collective layout");
            return b;
        };
        gate.sum[r] = buffer(
            g + offsetof(GateWorkspace, partial), LogitBytes, g + offsetof(GateWorkspace, logits), LogitBytes,
            g + offsetof(GateWorkspace, sum_notify), SumReq
        );
        gate.x[r] = buffer(
            input, XBytes, g + offsetof(GateWorkspace, x_shards), Ranks * XBytes, g + offsetof(GateWorkspace, x_notify),
            XReq
        );
        gate.selection[r] = buffer(
            g + offsetof(GateWorkspace, choice), sizeof(Selection), choices, SelectedBytes,
            g + offsetof(GateWorkspace, select_notify), SelectReq
        );
        ffn.hidden[r] = buffer(
            f + offsetof(FfnWorkspace, panel), sizeof(FfnWorkspace::panel), f + offsetof(FfnWorkspace, panels),
            sizeof(FfnWorkspace::panels), f + offsetof(FfnWorkspace, hidden_notify), HiddenReq
        );
    }
    // The binding initializes fresh workspace once. Replays retain cumulative notification counters.
    ffn.group = gate.group;
    for (unsigned r = 0; r < Ranks; ++r) {
        gate.group.local_rank = ffn.group.local_rank = r;
        const auto &g = gate_workspace[r], &f = ffn_workspace[r];
        reinterpret_cast<GateWorkspace *>(g.buffer.addr + g.start_offset)->table = gate;
        reinterpret_cast<FfnWorkspace *>(f.buffer.addr + f.start_offset)->table = ffn;
    }
}

inline void submit(
    const Cores &cores, const Shards &post_z, const Shards &xffn, const Shards &ffn_coeff, const Shards &gate_w,
    const Shards &bias, const Shards &external, const Shards &up_w, const Shards &down_w, const Shards &remote,
    const Shards &remote_ids, const Shards &selected, const Shards &dispatch, const Shards &packed,
    const Shards &hidden, const Shards &down, const Shards &x, const Shards &pre_mix, const Shards &gate_workspace,
    const Shards &ffn_workspace, unsigned local, unsigned requests
) {
    for (int kernel : {238, 244, 136}) {
        std::vector<CoreTaskArgs> blocks(Ranks);
        WseLaunchSpec launch;
        launch.thread_num = 4;
        for (unsigned r = 0; r < Ranks; ++r) {
            auto &block = blocks[r];
            if (kernel == 238) {
                block.add_input(xffn[r], gate_w[r], bias[r], external[r]);
                block.add_output(selected[r], dispatch[r], packed[r]);
                block.add_inout(gate_workspace[r]);
                block.add_scalar(local, requests);
            } else if (kernel == 244) {
                block.add_input(dispatch[r], packed[r], up_w[r], down_w[r]);
                block.add_output(hidden[r], down[r]);
                block.add_inout(ffn_workspace[r]);
            } else {
                block.add_input(selected[r], dispatch[r], down[r], remote[r], remote_ids[r], post_z[r], ffn_coeff[r]);
                block.add_output(x[r], pre_mix[r]);
                block.add_scalar(local);
            }
            launch.placement.emplace_back(cores[r]);
            launch.block_args.push_back(&block);
        }
        CoreTaskArgs task;
        task.launch_spec.set_block_num(Ranks);
        rt_submit_wse_task(kernel, task, launch);
        if (rt_is_fatal()) throw std::runtime_error("Draft MoE submission failed");
    }
}
}  // namespace dsv41::draft_moe
