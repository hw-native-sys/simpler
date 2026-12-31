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

#include "../../../operators/hc_ffn/kernels/orchestration/orchestration.h"

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
void decode_resident(const ChipTaskArgs &args, hc_ffn::WoHcStages &stages);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 976 + 111};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace dsv41;
    if (args.tensor_count() != 976 || args.scalar_count() != 111) throw std::invalid_argument("WO/HC field count");
    hc_ffn::WoHcStages stages;
    decode_resident(args, stages);
    hc_ffn::orchestrate_wo_hc(stages);
}

// ── Argument Decoding ─────────────────

namespace {
// Each producer appears once. Consumers borrow the packed suffixes and attention directly.
void decode_resident(const ChipTaskArgs &args, hc_ffn::WoHcStages &stages) {
    auto &[pack, wo, hc] = stages;

    pack.remote_mask = args.scalar<uint64_t>(1);
    if (args.scalar<unsigned>(0)) throw std::invalid_argument("resident case requires preloaded heads");
    for (unsigned i = 0; i < 64; ++i) {
        pack.cores[i] = (args.scalar<uint64_t>(2 + i / 8) >> (8 * (i % 8))) & 255;
        pack.io[i] = args.tensor(i).ref();
        pack.workspace[i] = args.tensor(64 + i).ref();
        pack.rotation[i] = args.tensor(128 + i).ref();
    }
    wo.exchange = args.scalar<unsigned>(10);
    unsigned selected = 0;
    for (unsigned r = 0; r < 80; ++r) {
        wo.cores[r] = (args.scalar<uint64_t>(21 + r / 8) >> (8 * (r % 8))) & 255;
        wo.arenas[r] = args.tensor(192 + r).ref();
        wo.attention[r] = args.tensor(272 + r).ref();
        wo.projection[r] = 64;
        if ((args.scalar<uint64_t>(11 + r / 64) >> (r % 64)) & 1u) {
            if (selected >= 64) throw std::invalid_argument("excess WO projection");
            unsigned rank = (args.scalar<uint64_t>(13 + selected / 8) >> (8 * (selected % 8))) & 255u;
            if (rank >= 64) throw std::invalid_argument("invalid WO rank");
            wo.projection[r] = rank;
            const auto &io = pack.io[16 * ((rank % 32) / 8) + 8 * (rank / 32) + rank % 8];
            if (io.dtype != DataType::UINT8 || io.ndims != 1 || io.nbytes() != 41984)
                throw std::invalid_argument("invalid WO pack record");
            auto &fields = wo.fields[selected];

            wo_projection::stage::bind_pack(fields, io);

            wo_projection::stage::bind_weights(fields, args.tensor(352 + selected).ref());
            ++selected;
        }
        hc.weights[r] = args.tensor(416 + r).ref();
        hc.workspace[r] = args.tensor(496 + r).ref();
        hc.activations[r] = {args.tensor(576 + 2 * r).ref(), wo.attention[r], args.tensor(577 + 2 * r).ref()};
        hc.results.post_z[r] = args.tensor(736 + r).ref();
        hc.results.xffn[r] = args.tensor(816 + r).ref();
        hc.results.ffn_coeff[r] = args.tensor(896 + r).ref();
        hc.placement[r] = args.scalar<uint64_t>(31 + r);
    }
    if (selected != 64) throw std::invalid_argument("missing WO projection");
}
}  // namespace
