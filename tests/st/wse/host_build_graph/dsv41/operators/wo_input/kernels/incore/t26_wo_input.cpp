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
#include "../../../../kernels/incore/kernel.h"
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../orchestration/layout.h"

namespace dsv41_rope {
using namespace pto;
using Fp8 = __fp8_e4m3;
using Bf16 = __bf16;

constexpr unsigned kChunk = 32;
constexpr unsigned kWidth = 512;
constexpr unsigned kTailStart = 448;

// One M32 cell with one valid column. Narrow elements leave padding to its right.
template <class T, int ValidRows = kChunk>
using Chunk = VecTileM32<T, kChunk, 128 / (kChunk * sizeof(T)), ValidRows, 1>;
template <class T>
using Peak = Chunk<T, 1>;
template <class T>
using ChunkMem = global_tensor<T, RowMajor<kChunk, 1>>;

template <bool Inverse>
[[gnu::always_inline]] inline void rotate_chunk(Chunk<Bf16> &output, Chunk<Bf16> &input, const float *rotation) {
    Chunk<float> values, partner, angles, partner_angles, cosine, sine;
    ChunkMem<float> rotation_mem(const_cast<float *>(rotation));
    TLOAD(angles, rotation_mem);
    TCVT(values, input);

    // Lane i ^ 1 holds the other channel and coefficient of the same pair.
    constexpr uint64_t xor_partner = 2ull | (4ull << 8);
    Chunk<uint32_t> distance;
    TEXPANDS(distance, 1u);
    TSHUF(partner, values, distance, xor_partner);
    TSHUF(partner_angles, angles, distance, xor_partner);

    CubeTileM32<uint32_t, kChunk, 1> row, odd;
    Chunk<float> parity;
    PredicateTile<Chunk<float>> odd_lane;
    dsv41::indices::row_indices(row);
    TANDS(odd, row, 1u);
    TCVT(parity, odd);
    TCMPS<CmpMode::NE>(odd_lane, parity, 0.f);
    cosine = angles;
    sine = partner_angles;
    TSEL(cosine, odd_lane, partner_angles, cosine);
    TSEL(sine, odd_lane, angles, sine);

    Chunk<float> direct, cross, plus, minus;
    TMUL(direct, values, cosine);
    TMUL(cross, partner, sine);
    TADD(plus, direct, cross);
    TSUB(minus, direct, cross);
    if constexpr (Inverse) {
        TSEL(plus, odd_lane, minus, plus);
        TCVT(output, plus);
    } else {
        TSEL(minus, odd_lane, plus, minus);
        TCVT(output, minus);
    }
}
}  // namespace dsv41_rope

namespace dsv41_rope {
// OCP MX32 quantization. Exponent extraction, zero/nonfinite selection,
// reciprocal construction and broadcast all stay in Tile registers. Only the
// final E8M0 byte and E4M3 code tile are written to SRAM.
[[gnu::always_inline]] inline void quantize_mx32(Chunk<Fp8> &codes, Chunk<Bf16> &input, uint8_t *scale) {
    Chunk<float> activation, scaled, lower, clipped;
    TCVT(activation, input);

    Chunk<uint16_t> magnitude;
    auto bits = reinterpret_tile<uint16_t>(input);
    auto &exponents = magnitude;
    using Exponent = Peak<uint16_t>;
    using Byte = Peak<uint8_t>;
    using Scale = Peak<float>;
    Exponent peak, exponent, at_least_eight, code, reciprocal_code, reciprocal_bits, special;
    // TSEL predicates use the same physical shape as the exponent operands.
    PredicateTile<Exponent> zero, nonfinite;
    TANDS(exponents, bits, 0x7f80);
    TCOLMAX(peak, exponents);
    TSHRS(exponent, peak, 7);
    TMAXS(at_least_eight, exponent, 8);
    TSUBS(code, at_least_eight, 8);
    TCMPS<CmpMode::EQ>(zero, code, 0);
    TCMPS<CmpMode::EQ>(nonfinite, exponent, 255);

    TEXPANDS(special, 254);
    TSUB(reciprocal_code, special, code);
    TSHLS(reciprocal_bits, reciprocal_code, 7);
    TEXPANDS(special, 0);
    TSEL(reciprocal_bits, zero, special, reciprocal_bits);
    TSEL(reciprocal_bits, nonfinite, special, reciprocal_bits);
    auto bf_reciprocal = reinterpret_tile<Bf16>(reciprocal_bits);
    Scale factor_inverse;
    TCVT(factor_inverse, bf_reciprocal);
    TCOLEXPANDMUL(scaled, activation, factor_inverse);
    TMAXS(lower, scaled, -448.f);
    TMINS(clipped, lower, 448.f);
    TCVT(codes, clipped);

    // The generic conversion has implementation-defined nonfinite encoding.
    // MX quantization requires E4M3FN 0x7f for every element in such a group.
    Exponent nonfinite_flag;
    Byte byte_flag;
    TEXPANDS(nonfinite_flag, 0);
    TEXPANDS(special, 1);
    TSEL(nonfinite_flag, nonfinite, special, nonfinite_flag);
    TCVT(byte_flag, nonfinite_flag);
    Chunk<uint8_t> group_flag, nan_codes, selected_codes;
    PredicateTile<Chunk<uint8_t>> group_mask;
    TCOLEXPAND(group_flag, byte_flag);
    TCMPS<CmpMode::EQ>(group_mask, group_flag, 1);
    TEXPANDS(nan_codes, 0x7f);
    auto code_bytes = reinterpret_tile<uint8_t>(codes);
    TSEL(selected_codes, group_mask, nan_codes, code_bytes);
    auto selected = reinterpret_tile<Fp8>(selected_codes);
    TCVT(codes, selected);

    // Store the E8M0 encoding itself, including reserved byte 255.
    TEXPANDS(special, 255);
    TSEL(code, nonfinite, special, code);
    Byte encoded_scale;
    TCVT(encoded_scale, code);
    global_tensor<uint8_t, RowMajor<1, 1>> scale_mem(scale);
    TSTORE(scale_mem, encoded_scale);
}
}  // namespace dsv41_rope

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
            peer::copy_bytes(codes_base + 4096 * t + 512 * h, packet + layout::PAYLOAD * h + 512 * t, 512);
            peer::copy_bytes(scales_base + 128 * t + 16 * h, packet + layout::PAYLOAD * h + 4096 + 16 * t, 16);
        }
}

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto bytes = [&](unsigned index) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[index]);
        return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
    };
    const unsigned pe = get_pe_id();
    const unsigned transfers = args[12];
    if (transfers & 8u) {
        if (!pe) {
            const uint64_t tag = static_cast<uint64_t>(args[11]);
            const uint32_t local_core = static_cast<uint32_t>((tag >> 8) & 0xffu);
            const uint32_t device = static_cast<uint32_t>(tag >> 16);
            const unsigned send_count = transfers >> 8;
            for (unsigned i = 0; i < send_count; ++i) {
                const uint64_t w0 = static_cast<uint64_t>(args[13 + 2 * i]);
                const uint64_t w1 = static_cast<uint64_t>(args[14 + 2 * i]);
                const uint32_t src_off = static_cast<uint32_t>(w0);
                const uint32_t dst_off = static_cast<uint32_t>(w0 >> 32);
                const uint32_t notify_off = static_cast<uint32_t>(w1);
                const uint32_t dst_core = static_cast<uint32_t>((w1 >> 32) & 0xffu);
                const uint32_t bytes_len = static_cast<uint32_t>(w1 >> 40);
                wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
                const wse::AllToAllVSend send{1u, src_off, dst_off, bytes_len, notify_off};
                wse::alltoallv(args, pair, &send, 1u, {});
            }
        }
        pipe_sync();
        return;
    }
    auto *io = bytes(0);
    auto *arena = bytes(1);
    auto group = wse::init_group(args, args[11]);
    auto block = wse::init_block_group(args);
    pipe_sync();
    group.sync();
    if (transfers & 4u) {
        const auto &hdr =
            *reinterpret_cast<const layout::ExchangeHeader *>(arena + layout::EXCHANGE + layout::ROT_META);
        const auto &attn_group =
            *reinterpret_cast<const wse::CollectiveGroup<64> *>(arena + layout::EXCHANGE + layout::ATTN_GROUP);
        const uint32_t ex_off = hdr.ex_off;
        const uint32_t device = hdr.device;
        const uint32_t local_core = hdr.local_core;
        if (!pe && (hdr.flags & 1u)) {
            wse::CollectiveGroup<2> hop{1u, {{{device, hdr.rot_hop_src_core}, {device, local_core}}}};
            wse::alltoallv(args, hop, nullptr, 0u, {ex_off + layout::ROT_HOP_NOTIFY, 2048u});
        }
        if (!pe && (hdr.flags & 2u)) {
            wse::CollectiveGroup<2> hop{1u, {{{device, hdr.attn_hop_src_core}, {device, local_core}}}};
            wse::alltoallv(args, hop, nullptr, 0u, {ex_off + layout::ATTN_HOP_NOTIFY, hdr.attn_hop_bytes});
        }
        if (hdr.rot_mode == 1u) {
            if (!pe) {
                const auto *rot_group =
                    reinterpret_cast<const wse::CollectiveGroup<64> *>(arena + layout::EXCHANGE + layout::ROT_TABLE);
                const auto *rot_bufs = reinterpret_cast<const std::array<wse::CollectiveBuffer, 64> *>(rot_group + 1);
                wse::broadcast(args, *rot_group, *rot_bufs, 2048u);
            }
        } else if (hdr.rot_mode == 2u) {
            if (!pe) {
                const auto *sends =
                    reinterpret_cast<const wse::AllToAllVSend *>(arena + layout::EXCHANGE + layout::ROT_SENDS);
                const uint32_t rot_bytes = transfers >> 8;
                wse::alltoallv(
                    args, attn_group, sends, hdr.rot_send_count, {ex_off + layout::ROT_BCAST_NOTIFY, rot_bytes}
                );
            }
        }
        if (hdr.flags & 4u) {
            // Wait for any 1-hop external attention head to land in GATHERED before scattering rows.
            if (hdr.flags & 8u) {
                pipe_sync();
                group.sync();
            }
            if (!pe) {
                const auto *sends =
                    reinterpret_cast<const wse::AllToAllVSend *>(arena + layout::EXCHANGE + layout::ATTN_SENDS);
                wse::alltoallv(
                    args, attn_group, sends, hdr.attn_send_count,
                    {ex_off + layout::ATTN_DIST_NOTIFY, hdr.attn_dist_bytes}
                );
            }
            if (hdr.flags & 8u) {
                pipe_sync();
                group.sync();
            }
        }
        pipe_sync();
        block.sync();
    }
    auto *rotation = bytes(2);
    if (transfers & 1) rotation = arena + layout::ROTATION;
    pipe_sync();
    block.sync();
    auto local_head = [&](unsigned token) {
        return reinterpret_cast<Bf16 *>((transfers & 2) ? io + layout::HEADS + token * 1024 : bytes(3 + token));
    };
    pack_wo_head(pe, local_head, reinterpret_cast<float *>(rotation), arena + layout::PACKET);
    pipe_sync();
    block.sync();
    if (pe == 0) {
        const auto *collective = reinterpret_cast<const wse::CollectiveGroup<layout::RANKS> *>(arena + layout::TABLE);
        const auto *buffers =
            reinterpret_cast<const std::array<wse::CollectiveBuffer, layout::RANKS> *>(collective + 1);
        wse::allgather(args, *collective, *buffers, layout::PAYLOAD);
    }
    block.sync();
    auto *codes = io + ((transfers & 2u) ? layout::CODES : 0);
    unpack_wo_heads(pe, arena + layout::GATHERED, codes, codes + 32768);
    pipe_sync();
}
