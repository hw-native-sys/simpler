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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/allreduce/inplace.h"
#include "weights_path.hpp"
#include "../orchestration/layout.h"
using namespace dsv41_li_frontend;
extern "C" void weights80_entry4threads(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    const auto &table = *reinterpret_cast<const Tensor *>(args[1]);
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(table.buffer.addr + table.start_offset);
    const unsigned rank = args[3], device = args[4], phase = args[5], pe = get_pe_id(), mode = args[6], owner = args[7];
    auto barrier = wse::init_group(args, pe);
    auto lane = peer::mixed_group(base, layout::ARENA, rank, 80, endpoints, device, &barrier);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + layout::OBS) + pe * 80;
    auto *partial = reinterpret_cast<float *>(base + layout::PARTIAL);
    if (phase == 0) {
        if (mode)
            operator_linx::invoke(args, [&] {
                weights_project_partial<64, 8>(
                    reinterpret_cast<__bf16 *>(base + layout::XP), reinterpret_cast<__bf16 *>(base + layout::WT),
                    partial
                );
            });
        if (pe == 0) {
            // Each FP32 row has one reduction owner. Local readers consume SRAM directly.
            for (unsigned row = 0; row < 8; ++row)
                if (endpoints[row].device_id != device) lane.publish(partial + row * 32, 128);
        }
    } else if (pe == 0) {
        allreduce::sum_inplace<8, 32, 32, 80>(
            lane, {partial}, phase == 1 ? allreduce::Phase::Reduce : allreduce::Phase::Gather, 0, owner
        );
        if (phase == 2 && rank == owner)
            weights_postprocess<8>(partial, reinterpret_cast<__bf16 *>(base + layout::RESULT), 1.f / 64, pe);
    }
}

extern "C" void kernel_entry(int64_t *args) { weights80_entry4threads(args); }
