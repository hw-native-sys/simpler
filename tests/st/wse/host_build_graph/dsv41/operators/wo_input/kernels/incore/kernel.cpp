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
#include <wse/group.h>
#include "../orchestration/layout.h"
#include "../../../../common/exchange/rows.h"
#include "mx32_tile.h"
namespace {
using namespace dsv41_rope;

template <bool Rotate>
[[gnu::always_inline]] inline void pack_group(Bf16 *input, const float *rotation, Fp8 *codes, uint8_t *scale) {
    Chunk<Bf16> values;
    Chunk<Fp8> packed;
    ChunkMem<Bf16> source(input);
    ChunkMem<Fp8> destination(codes);
    TLOAD(values, source);
    if constexpr (Rotate) {
        Chunk<Bf16> rotated;
        rotate_chunk<true>(rotated, values, rotation);
        quantize_mx32(packed, rotated, scale);
    } else {
        quantize_mx32(packed, values, scale);
    }
    TSTORE(destination, packed);
}

static void pack_wo_head(unsigned rank, unsigned pe, Bf16 *heads, float *rotation_base, uint8_t *packet_base) {
    if (rank >= 64) return;
    uint8_t *packet = packet_base + (rank % 8) * 4224;
    for (unsigned t = 2 * pe; t < 2 * (pe + 1); ++t) {
        const float *rotation = rotation_base + 64 * t;
        for (unsigned col = 0; col < kWidth; col += kChunk) {
            auto *input = heads + kWidth * t + col;
            auto *codes = reinterpret_cast<Fp8 *>(packet + kWidth * t + col);
            auto *scale = packet + 4096 + 16 * t + col / kChunk;
            if (col >= kTailStart) pack_group<true>(input, rotation + col - kTailStart, codes, scale);
            else pack_group<false>(input, nullptr, codes, scale);
        }
    }
}
static void collect_wo_heads(
    unsigned rank, unsigned pe, uint8_t *packet_base, uint32_t *prefix, uint8_t *codes_base, uint8_t *scales_base,
    const peer::Group &lane, const wse::BlockGroup &block
) {
    if (rank >= 64) return;
    auto *packet = packet_base;
    exchange::allgather_inplace(lane, pe, prefix, packet);
    block.sync();
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t)
        for (unsigned h = 0; h < 8; ++h) {
            exchange::copy_bytes(codes_base + 4096 * t + 512 * h, packet + 4224 * h + 512 * t, 512);
            exchange::copy_bytes(scales_base + 128 * t + 16 * h, packet + 4224 * h + 4096 + 16 * t, 16);
        }
}

}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = reinterpret_cast<uint8_t *>(reinterpret_cast<Tensor *>(args[0])->buffer.addr) +
                  reinterpret_cast<Tensor *>(args[0])->start_offset;
    const unsigned phase = args[3], rank = args[4], pe = get_pe_id();
    auto block = wse::init_block_group(args);
    if (phase == 27)
        pack_wo_head(
            rank, pe, reinterpret_cast<Bf16 *>(arena + layout::HEADS),
            reinterpret_cast<float *>(arena + layout::ROTATION), arena + layout::PACKET
        );
    else {
        const unsigned local_group = rank / 32;
        auto barrier = wse::init_group(args, local_group * 4 + pe);
        auto *tensor = reinterpret_cast<Tensor *>(args[1]);
        auto *table = reinterpret_cast<const peer::Endpoint *>(
            reinterpret_cast<const uint8_t *>(tensor->buffer.addr) + tensor->start_offset
        );
        auto lane = peer::mixed_group(arena + layout::PACKET, 33792, rank % 8, 8, table, args[5], &barrier);
        lane.observations = reinterpret_cast<peer::RouteObservation *>(arena + layout::OBS) + pe * 8;
        collect_wo_heads(
            rank, pe, arena + layout::PACKET, reinterpret_cast<uint32_t *>(arena + layout::PREFIX),
            arena + layout::CODES, arena + layout::SCALES, lane, block
        );
    }
}
