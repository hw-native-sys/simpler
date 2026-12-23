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
#include <wse/collective.h>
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

template <class HeadAt>
static void pack_wo_head(unsigned pe, HeadAt head_at, float *rotation_base, uint8_t *packet) {
    for (unsigned t = 2 * pe; t < 2 * (pe + 1); ++t) {
        const float *rotation = rotation_base + 64 * t;
        auto *row = head_at(t);
        for (unsigned col = 0; col < kWidth; col += kChunk) {
            auto *input = row + col;
            auto *codes = reinterpret_cast<Fp8 *>(packet + kWidth * t + col);
            auto *scale = packet + 4096 + 16 * t + col / kChunk;
            if (col >= kTailStart) pack_group<true>(input, rotation + col - kTailStart, codes, scale);
            else pack_group<false>(input, nullptr, codes, scale);
        }
    }
}
static void unpack_wo_heads(unsigned pe, uint8_t *packet, uint8_t *codes_base, uint8_t *scales_base) {
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t)
        for (unsigned h = 0; h < 8; ++h) {
            exchange::copy_bytes(codes_base + 4096 * t + 512 * h, packet + 4224 * h + 512 * t, 512);
            exchange::copy_bytes(scales_base + 128 * t + 16 * h, packet + 4224 * h + 4096 + 16 * t, 16);
        }
}

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto bytes = [&](unsigned index) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[index]);
        return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
    };
    auto *arena = bytes(0);
    const unsigned pe = get_pe_id();
    auto group = wse::init_group(args, args[18]);
    auto block = wse::init_block_group(args);
    // The existing input barrier orders all resets before the first AllGather push.
    if (pe == 0) {
        constexpr auto count = wse::allgather_requirements(8, 0, 4224).counter_count;
        static_assert(count == 3 && count * sizeof(uint32_t) <= layout::ARENA - layout::NOTIFY);
        auto *notify = reinterpret_cast<uint32_t *>(arena + layout::NOTIFY);
        for (unsigned i = 0; i < count; ++i)
            notify[i] = 0;
    }
    pipe_sync();
    group.sync();
    auto head = [&](unsigned token, uint64_t) {
        return bytes(2 + token);
    };
    const unsigned transfers = args[19];
    if (transfers & 2) exchange::gather_rows(pe, 1, 8, exchange::UniformColumns{1024}, head, arena + layout::HEADS);
    auto *rotation = bytes(1);
    if (transfers & 1) {
        // Gathered codes become live only after rotation has drained on every PE.
        exchange::gather_input(pe, *reinterpret_cast<const Tensor *>(args[1]), arena + layout::CODES, 2048);
        rotation = arena + layout::CODES;
    }
    pipe_sync();
    block.sync();
    auto local_head = [&](unsigned token) {
        return reinterpret_cast<Bf16 *>((transfers & 2) ? arena + layout::HEADS + token * 1024 : bytes(2 + token));
    };
    pack_wo_head(pe, local_head, reinterpret_cast<float *>(rotation), arena + layout::PACKET);
    pipe_sync();
    block.sync();
    if (pe == 0) {
        const auto *ranks = reinterpret_cast<const std::array<uint32_t, 8> *>(arena + layout::TABLE);
        const auto *buffers = reinterpret_cast<const std::array<wse::CollectiveBuffer, 8> *>(ranks + 1);
        // The parent may span four Devices. Head groups stay within one Device.
        const auto first = group.rank() / 64 * 64;
        wse::allgather(args, wse::GroupRanks<8>{group, *ranks, first}, *buffers, 4224);
    }
    block.sync();
    unpack_wo_heads(pe, arena + layout::GATHERED, arena + layout::CODES, arena + layout::SCALES);
    pipe_sync();
}
