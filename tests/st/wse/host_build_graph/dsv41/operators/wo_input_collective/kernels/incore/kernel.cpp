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
#include <cstring>
#include "../../../wo_input/kernels/incore/mx32_tile.h"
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
    uint8_t *packet = packet_base;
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

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    using namespace pto;
    using namespace layout::wo_input;
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
    const unsigned rank = args[2], pe = get_pe_id();
    auto *packet = base + layout::PACKET;
    auto *codes = base + layout::CODES;
    auto *scales = base + layout::SCALES;
    if (args[1] == 27) {
        pack_wo_head(
            rank, pe, reinterpret_cast<Bf16 *>(base + layout::HEADS),
            reinterpret_cast<float *>(base + layout::ROTATION), WoPlan == 0 ? codes : packet
        );
        return;
    }
    const auto block = wse::init_block_group(args);
    if (pe == 0) {
        const auto group = wse::init_group(args, rank / 32);
        if (group.size() != Heads || group.rank() != rank % Heads) throw std::logic_error("unexpected WO head order");
        auto copy = [&](uint32_t tag, DmaCollective kind, uint8_t *src, size_t payload) {
            dma_collective_async(
                src ? group.address(src) : kDmaUnused, payload, kind, group, {DmaAccess::Write},
                DmaTrafficClass::Deterministic, tag
            );
            group.sync();
        };
        if constexpr (WoPlan == 0) {
            copy(TAG_HEADS, DmaCollective::AllGather, codes, Packet);
        } else if constexpr (WoPlan == 1) {
            auto *root = group.rank() == 0 ? codes : nullptr;
            copy(TAG_ROOT, DmaCollective::Gather, packet, Packet);
            copy(TAG_BROADCAST, DmaCollective::Broadcast, root, Heads * Packet);
        } else {
            // Transpose [head, token] into [token, head] before replicating token rows.
            if constexpr (WoPlan == 2) {
                copy(TAG_EXCHANGE_CODES, DmaCollective::AllToAll, packet, 512);
                copy(TAG_EXCHANGE_SCALES, DmaCollective::AllToAll, packet + Codes, 16);
            } else {
                // Centralized transpose for comparison with the distributed AllToAll.
                const bool root = group.rank() == 0;
                copy(TAG_ROOT, DmaCollective::Gather, packet, Packet);
                if (root) {
                    for (unsigned t = 0; t < 8; ++t) {
                        for (unsigned h = 0; h < Heads; ++h) {
                            const auto *head = codes + h * Packet;
                            std::memcpy(packet + t * Codes + h * 512, head + t * 512, 512);
                            std::memcpy(packet + Heads * Codes + t * Scales + h * 16, head + Codes + t * 16, 16);
                        }
                    }
                }
                copy(TAG_SCATTER_CODES, DmaCollective::Scatter, root ? packet : nullptr, Codes);
                copy(TAG_SCATTER_SCALES, DmaCollective::Scatter, root ? packet + Heads * Codes : nullptr, Scales);
            }
            copy(TAG_TOKEN_CODES, DmaCollective::AllGather, codes, Codes);
            copy(TAG_TOKEN_SCALES, DmaCollective::AllGather, scales, Scales);
        }
    }
    block.sync();
    for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
        if constexpr (WoPlan >= 2) {
            std::memcpy(codes + t * Codes, packet + t * Codes, Codes);
            std::memcpy(scales + t * Scales, packet + Heads * Codes + t * Scales, Scales);
        } else {
            for (unsigned h = 0; h < Heads; ++h) {
                std::memcpy(codes + t * Codes + 512 * h, packet + h * Packet + t * 512, 512);
                std::memcpy(scales + t * Scales + 16 * h, packet + h * Packet + Codes + t * 16, 16);
            }
        }
    }
}
