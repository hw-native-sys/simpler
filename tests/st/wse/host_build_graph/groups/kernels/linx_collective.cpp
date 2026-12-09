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
#include <wse/dma.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>
#include <stdexcept>
#include "tensor.h"

namespace {
constexpr uint32_t Width = 32, Elements = Width * Width, Slot = 4096;
float *data(int64_t descriptor) {
    const auto &t = *reinterpret_cast<const Tensor *>(descriptor);
    return reinterpret_cast<float *>(t.buffer.addr) + t.start_offset / sizeof(float);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    using namespace pto;
    auto *arena = data(args[0]), *published = data(args[1]);
    const uint32_t device = args[2], core_rank = args[3], generation = args[4], empty = args[5], phase = args[6];
    const auto pe = get_pe_id();
    const uint32_t pe_rank = pe == 1 ? 0 : 1, rank = 4 * device + 2 * core_rank + pe_rank;
    auto group = wse::init_group(args, 0);
    auto block = wse::init_block_group(args);
    if ((pe != 1 && pe != 3) || pto::get_thread_idx() != static_cast<unsigned>(pe) ||
        group.rank() != 2 * core_rank + pe_rank || group.size() != 4 || block.rank() != pe_rank || block.size() != 2)
        throw std::runtime_error("native LINX PE or WSE group identity mismatch");
    auto *input = arena + pe * Slot, *local = input + Elements, *inbox = input + 2 * Elements;
    auto *out = input + 3 * Elements, *destination = published + rank * Elements;
    const bool no_work = empty && pe == 3;
    using Matrix = global_tensor<float, RowMajor<Width, Width>>;
    Matrix source(input), weights(arena + 4 * Slot), scratch(local), publication(destination);
    Matrix fetched(inbox), output(out);
    if (phase == 0) {
        if (no_work) {
            for (uint32_t i = 0; i < Elements; ++i)
                destination[i] = 0;
        } else {
            CubeTileM32<float, Width, Width> a;
            CubeTileN8<float, Width, Width> b;
            CubeAccumulatorM32<float, Width, Width> result;
            TLOAD(a, source);
            TLOAD(b, weights);
            TMATMUL(result, a, b);
            TSTORE(scratch, result);
            pipe_sync();
            if (local[0] != 2 * input[0] || local[Elements - 1] != 2 * input[Elements - 1])
                throw std::runtime_error("LINX matrix store is not visible to scalar consumption");
            Tile<Location::Vec, float, Width, Width> values, shifted;
            TLOAD(values, scratch);
            TADDS(shifted, values, static_cast<float>(pto::get_thread_idx()));
            TSTORE(publication, shifted);
        }
        pipe_sync();
        block.sync();
        group.sync();
        return;
    }
    const auto producer = (rank + 1) % 16;
    const wse::DmaTransfer transfer{
        reinterpret_cast<uint64_t>(inbox),
        reinterpret_cast<uint64_t>(published + producer * Elements),
        1,
        Elements * sizeof(float),
        Elements * sizeof(float),
        Elements * sizeof(float),
        0,
        0
    };
    const auto event = wse::dma_submit(args, transfer);
    wse::dma_wait(args, event);
    wse::dma_release(args, event);
    block.sync();
    if (no_work) {
        for (uint32_t i = 0; i < Elements; ++i)
            out[i] = 0;
    } else {
        Tile<Location::Vec, float, Width, Width> values, shifted;
        TLOAD(values, fetched);
        TADDS(shifted, values, static_cast<float>(1000 * generation + pto::get_thread_idx()));
        TSTORE(output, shifted);
    }
    auto *observed = reinterpret_cast<uint32_t *>(arena + 17 * Elements) + 8 * pe;
    observed[0] = get_core_id();
    observed[1] = pe;
    observed[2] = pto::get_thread_idx();
    observed[3] = rank;
    observed[4] = generation;
    group.sync();
    block.sync();
}
