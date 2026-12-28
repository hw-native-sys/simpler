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
#include "draft.h"

namespace {
using namespace dsv41::draft_moe;
constexpr unsigned RootTensors = Ranks * 12;
constexpr unsigned RootScalars = dsv41::core_words(Ranks) + 2;
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = RootTensors + RootScalars};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != RootTensors || root.scalar_count() != RootScalars)
        throw std::invalid_argument("Draft MoE arguments");
    Cores cores{};
    Shards post_z, xffn, ffn_coeff, gate_w, bias, external, up_w, down_w, remote, remote_ids, selected, dispatch,
        packed, hidden, down, x, pre_mix, gate_workspace, ffn_workspace;
    for (unsigned r = 0; r < Ranks; ++r) {
        cores[r] = dsv41::physical_core_id(root, 0, r, dsv41::interleaved_owner(r));
        // Public adjacent operands share a Root slot to stay within the 1024-Tensor ABI.
        auto field = [&](unsigned slot, uint32_t offset, uint32_t size, uint32_t total) {
            const auto &v = root.tensor(slot * Ranks + r).ref();
            if (v.ndims != 1 || v.dtype != DataType::UINT8 || v.nbytes() != total || !v.is_contiguous)
                throw std::invalid_argument("Draft MoE invalid root slice");
            return v.view(&size, &offset);
        };
        selected[r] = field(0, 0, SelectedBytes, SelectedBytes + sizeof(Dispatch));
        dispatch[r] = field(0, SelectedBytes, sizeof(Dispatch), SelectedBytes + sizeof(Dispatch));
        packed[r] = root.tensor(Ranks + r).ref();
        hidden[r] = field(2, 0, 2 * HiddenBytes, 2 * HiddenBytes + 2 * XBytes);
        down[r] = field(2, 2 * HiddenBytes, 2 * XBytes, 2 * HiddenBytes + 2 * XBytes);
        x[r] = field(3, 0, 4 * XBytes, 4 * XBytes + 128);
        pre_mix[r] = field(3, 4 * XBytes, 128, 4 * XBytes + 128);
        gate_workspace[r] = root.tensor(4 * Ranks + r).ref();
        ffn_workspace[r] = root.tensor(5 * Ranks + r).ref();
        post_z[r] = root.tensor(6 * Ranks + r).ref();
        xffn[r] = root.tensor(7 * Ranks + r).ref();
        ffn_coeff[r] = root.tensor(8 * Ranks + r).ref();
        constexpr auto gate = GateBytes + BiasBytes + 5280;
        gate_w[r] = field(9, 0, GateBytes, gate);
        bias[r] = field(9, GateBytes, BiasBytes, gate);
        external[r] = field(9, GateBytes + BiasBytes, 5280, gate);
        up_w[r] = field(10, 0, up_bytes(r), up_bytes(r) + DownBytes);
        down_w[r] = field(10, up_bytes(r), DownBytes, up_bytes(r) + DownBytes);
        constexpr auto remote_bytes = TopK * XBytes, ids = Tokens * TopK * 4;
        remote[r] = field(11, 0, remote_bytes, remote_bytes + ids);
        remote_ids[r] = field(11, remote_bytes, ids, remote_bytes + ids);
    }
    const auto local = root.scalar<unsigned>(RootScalars - 2), requests = root.scalar<unsigned>(RootScalars - 1);
    validate(
        cores, post_z, xffn, ffn_coeff, gate_w, bias, external, up_w, down_w, remote, remote_ids, selected, dispatch,
        packed, hidden, down, x, pre_mix, gate_workspace, ffn_workspace, local, requests
    );
    submit(
        cores, post_z, xffn, ffn_coeff, gate_w, bias, external, up_w, down_w, remote, remote_ids, selected, dispatch,
        packed, hidden, down, x, pre_mix, gate_workspace, ffn_workspace, local, requests
    );
}
