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
#include "tensor.h"
#include "intrinsic.h"
#include "wse/urma.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/exchange/rows.h"
#include "../../../../common/mx_quant.h"
#include "../../../../common/linx_core_context.h"
#include "select_six.h"

// Gate operator: DeepSeek V4.1 MoE routing.
//
// Computation outline (four mathematical steps, with corresponding stages):
//   logits = Xffn[8,5120] @ W[5120,384] -> [8,384] (one score per expert), stages 38->39
//   score  = sqrt(softplus(logit)) = sqrt(log(1+exp(logit))), stage 40
//   top-6  = argmax_k(rank), rank = score + bias (bias affects ordering, not weights;
//                                                   stable ordering favors smaller indices), stage 40
//   weight = score[top6] / sum(score[top6]) * 1.5, stage 40
//   Shared expert: unconditionally receives all 8 local tokens (excluded from top-6), stages 41/43
//
// Inputs: Xffn[8,5120] BF16, W[5120,384] BF16, bias[384] FP32,
//       external_q/s (prequantized cross-rank FP8 for reusing remote tokens)
// Outputs: ExpertID[6]+RouteWeight[6] per token,
//       expert_input_q/s (FP8 E4M3 codes + E8M0 scales for downstream expert FFNs)
//
// Source pipeline (6 device stages on a 120-core die):
//   38 gate_partial      Xffn[8,64] * W[64,384] -> partial logits[8,384] (80 cores, K partition)
//   39 gate_sum          allreduce of 80 partial sums -> complete logits[8,384]
//   40 gate_select       sqrtsoftplus + top-6 -> ExpertID[8,6] + RouteWeight[8,6] (8 query roots)
//   41 gate_route        assigns (rank,token) rows to expert slots
//   42 pack_routed_input quantizes local Xffn -> FP8 and copies remote FP8 (routed slots 0..2)
//   43 pack_shared_input quantizes all 8 local tokens -> FP8 (shared slot)
//
// K partition: each of 80 cores holds Xffn[8,64] (one hidden slice) and W[64,384].
// gate_partial produces partial logits; gate_sum reduces them.

namespace {
using namespace pto;

// Top-6 selection result for one query token.
struct Selection {
    int32_t ids[6];
    float weights[6];
};

// Origin of one routed activation row: (source rank, token index).
struct Origin {
    uint32_t rank, token;
};

// Routing pair: position in the token's top-6 selection and its routing weight.
struct Pair {
    int32_t choice;
    float weight;
};

// Linearly searches for expert among a token's 6 selected experts.
// Returns its position [0..5], or -1 when not selected.
// For only 6 entries, the source rationale favors a scalar scan over a lookup table.
int choice(const Selection &s, unsigned expert) {
    for (int j = 0; j < 6; ++j)
        if (s.ids[j] == int(expert)) return j;
    return -1;
}

// Eight independent MX32 rows fit one M16 compute tile. A PE handles 40
// consecutive groups, so every iteration has eight complete rows.
constexpr unsigned QuantGroups = 8;
template <bool RoundUp = false>
[[gnu::always_inline]] inline void quantize_mx32(const __bf16 *source, uint8_t *codes, uint8_t *scales) {
    VecTileM16<__bf16, QuantGroups, 32> input;
    VecTileM16<__fp8_e4m3, QuantGroups, 32> packed;
    global_tensor<__bf16, RowMajor<QuantGroups, 32>> src(source);
    global_tensor<__fp8_e4m3, RowMajor<QuantGroups, 32>> dst(reinterpret_cast<__fp8_e4m3 *>(codes));
    TLOAD(input, src);
    if constexpr (RoundUp) {
        using Values = VecTileM16<float, QuantGroups, 32>;
        using Scale = VecTileM16<float, QuantGroups, 1>;
        Values values, magnitude, normalized;
        VecTileM16<float, QuantGroups, 32, QuantGroups, 1> maximum;
        Scale peak, bounded, raw_scale, factor;
        VecTileM16<__fp8_e8m0, QuantGroups, 1> encoded;
        TCVT(values, input);
        TABS(magnitude, values);
        TROWMAX(maximum, magnitude);
        TROWEXPAND(peak, maximum);
        TMAXS(bounded, peak, 1e-4f);
        TMULS(raw_scale, bounded, 1.f / 448.f);
        TCVT<LINX_RUP>(encoded, raw_scale);
        TCVT(factor, encoded);
        TROWEXPANDDIV(normalized, values, factor);
        TCVT<LINX_RNE>(packed, normalized);
        global_tensor<__fp8_e8m0, RowMajor<QuantGroups, 1>> dst_scale(reinterpret_cast<__fp8_e8m0 *>(scales));
        TSTORE(dst_scale, encoded);
    } else {
        VecTileM16<uint8_t, QuantGroups, 1> scale;
        global_tensor<uint8_t, RowMajor<QuantGroups, 1>> dst_scale(scales);
        dsv41::quantize_ocp32_groups<QuantGroups>(input, packed, scale);
        TSTORE(dst_scale, scale);
    }
    TSTORE(dst, packed);
}
}  // namespace

// Stage 38, gate_partial: per-core GEMM partitioned along K (hidden=5120).
// Each of 80 cores holds Xffn[8,64] (one K slice) and W[64,384].
// Each of 4 PEs computes 96 of the 384 expert columns in 6 tiles with N=16.
// Output: partial FP32 logits[8,384], reduced by gate_sum.
void gate_partial(unsigned rank, unsigned pe, __bf16 *x_input, __bf16 *weight, float *scores) {
    if (rank >= 80) return;
    // Each PE owns 96 expert columns: [96*pe, 96*(pe+1)).
    for (unsigned n = 96 * pe; n < 96 * (pe + 1); n += 16) {
        CubeTileM32<__bf16, 8, 64> x;          // M=8 (batch), K=64 (hidden slice)
        CubeTileN8<__bf16, 64, 16> w;          // K=64, N=16 (expert slice)
        CubeAccumulatorM32<float, 8, 16> acc;  // FP32 accumulator
        global_tensor<__bf16, RowMajor<8, 64>> src(x_input);
        global_tensor<__bf16, RowMajor<64, 384>> wt(weight + n);
        global_tensor<float, RowMajor<8, 384>> logits(scores + n);
        TLOAD(x, src);
        TLOAD(w, wt);
        TMATMUL(acc, x, w);
        TSTORE(logits, acc);
    }
}

// Stage 39, gate_sum: reduces 80 K-slice partial sums into complete logits[8,384].
void gate_sum(unsigned rank, unsigned pe, float *scores, const peer::Group &lane, allreduce::Phase phase) {
    if (rank >= 80) return;
    allreduce::Fp32View<2, 384, 384> view{scores + 768 * pe};
    allreduce::sum_inplace<2, 384, 384, 80>(lane, view, phase);
}

// Stage 40, gate_select: each query root computes sqrtsoftplus + top-6.
// Each of 8 query roots (ranks 0..7) selects 6 experts from 384 scores.
//
// Active implementation: bucket radix-select with 4 cooperating PEs (select_six_radix):
//   - Distributed sqrtsoftplus: each PE computes its 96-element slice and reuses tile registers.
//   - 4 PEs cooperate on histogram + cumsum + compact; TMOV through shared tile registers rendezvous.
//
// The pinned source reports 5-15x fewer operations for bucket selection at 384->6 (topk-scalar-vs-tile-radix-gate);
// this is not a measurement from this migration.
void gate_select(
    unsigned rank, unsigned pe, float *score_table, float *bias, Selection *selection, gate_math::RadixScratch *scratch
) {
    if (rank >= 8) return;
    float *scores = score_table + 384 * rank;
    auto &s = *selection;
    auto &rs = *scratch;
    // Bucket radix-select with 4 cooperating PEs (shared-tile relay, no block.sync).
    gate_math::select_six_radix(scores, bias, s.ids, s.weights, rs, pe);
}

// Stage 41, gate_route: assigns (rank,token) rows to expert slots.
//
// Each slot root selects incoming token rows from ExpertID decisions and remote routing requests.
// Routing is inherently scalar: each destination depends on a data-dependent ExpertID, and the row count
// is small (<= capacity, typically 16). Scalar loops build ordered
// (origin, pair) lists for downstream expert computation.
//
// Slot 3 is the shared expert: it unconditionally receives all 8 local tokens.
void gate_route(
    unsigned capacity, uint32_t *slot_meta, Selection *table, Origin *map, Pair *pair, Origin *routes,
    uint64_t *count_output
) {
    auto *meta = slot_meta;
    if (!meta[0] || meta[1]) return;
    unsigned slot = meta[0] - 1, requests = meta[2], count = 0;
    auto *ids = table;
    auto *origins = map;
    auto *pairs = pair;
    bool local[8] = {};
    // Processes remote routing requests (tokens from other ranks) first.
    for (unsigned j = 0; j < requests; ++j) {
        Origin tag = routes[j];
        if (tag.token >= 8 || tag.rank >= meta[3]) __builtin_trap();
        int index = tag.rank || slot == 3 ? -1 : choice(ids[tag.token], slot);
        if (!tag.rank) local[tag.token] = true;
        if (slot != 3 && !tag.rank && index < 0) continue;
        if (count >= capacity) __builtin_trap();
        origins[count] = tag;
        pairs[count++] = {index, index < 0 ? 0.f : ids[tag.token].weights[index]};
    }
    // Appends local tokens that selected this slot but are absent from the requests.
    for (unsigned t = 0; t < 8 && slot < 3; ++t) {
        int index = choice(ids[t], slot);
        if (local[t] || index < 0) continue;
        if (count >= capacity) __builtin_trap();
        origins[count] = {0, t};
        pairs[count++] = {index, ids[t].weights[index]};
    }
    *count_output = count;
}

// Stage 42, pack_routed_input: quantizes/copies routed activations into slot inputs.
//
// For each routed row in this slot (routed slots 0..2):
//   - Remote token (rank > 0): copies prequantized FP8 from the EP exchange buffer.
//   - Local token (rank == 0): tile operations convert Xffn BF16 -> FP8 E4M3 + E8M0.
//
// Each token has 5120 dimensions = 160 MX32 groups of 32. Each of 4 PEs handles 40 groups.
inline void pack_routed_input(
    unsigned pe, uint32_t *slot_meta, uint64_t *count, Origin *map, uint8_t *packed_q, uint8_t *packed_s,
    uint8_t *external_q, uint8_t *external_s, __bf16 *x_full
) {
    auto *meta = slot_meta;
    if (!meta[0] || meta[0] == 4 || meta[1]) return;
    unsigned remote = 0;
    for (unsigned r = 0; r < *count; ++r) {
        auto tag = map[r];
        const unsigned row = tag.rank ? remote++ : 0;
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += QuantGroups) {
            auto *q = packed_q + 5120 * r + 32 * g;
            auto *s = packed_s + 160 * r + g;
            if (tag.rank) {
                // Remote rows retain their exchanged FP8 codes and E8M0 scales.
                exchange::copy_bytes(q, external_q + 5120 * row + 32 * g, 32 * QuantGroups);
                exchange::copy_bytes(s, external_s + 160 * row + g, QuantGroups);
            } else {
                // Local rows quantize their BF16 input to FP8 E4M3 and E8M0.
                // Recipes routing-v2 rounds the MX32 E8M0 scale up for local routed rows.
                // The shared slot keeps OCP and cross-rank requests copy prequantized FP8
                // codes and scales.
                quantize_mx32<true>(x_full + 5120 * tag.token + 32 * g, q, s);
            }
        }
    }
}

// Stage 43, pack_shared_input: quantizes all 8 local tokens for the shared expert.
//
// The shared slot (slot 4) receives all 8 local tokens; the shared expert sees every token.
// Tile operations convert each token's Xffn BF16 -> FP8 E4M3 + E8M0.
void pack_shared_input(
    unsigned pe, uint32_t *slot_meta, uint64_t *count, Origin *map, __bf16 *x_full, uint8_t *input_q, uint8_t *input_s
) {
    if (slot_meta[0] != 4) return;
    for (unsigned r = 0; r < *count; ++r) {
        unsigned t = map[r].token;
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += QuantGroups)
            quantize_mx32(x_full + 5120 * t + 32 * g, input_q + 5120 * r + 32 * g, input_s + 160 * r + g);
    }
}

#include "../orchestration/layout.h"
static_assert(sizeof(gate_math::RadixScratch) == 6464);

namespace {
struct Packet {
    uint8_t q[8 * 5120], s[8 * 160];
    Pair routes[8];
};
static_assert(sizeof(Packet) == dsv41::gate::PacketBytes);

void dispatch_ep2(
    int64_t *args, unsigned pe, unsigned slot, unsigned layer, Packet *tx, Selection *selected, __bf16 *full,
    uint8_t *q, uint8_t *s, Origin *map, Pair *pairs, uint64_t *count
) {
    const unsigned device = args[3], remote = uint64_t(args[2]) >> 32, core = get_core_id();
    const unsigned id = dsv41::gate::window_base(layer, slot);
    // Both devices use the same physical placement for each slot root.
    const wse::UrmaWindow src{device, core, id, 1}, dst{remote, core, id + 1, 1};
    auto block = wse::init_block_group(args);
    for (unsigned t = pe; t < 8; t += 4) {
        const auto &row = selected[t];
        const int local = choice(row, slot), other = choice(row, slot + 3);
        if (local < 0 || other < 0) throw std::invalid_argument("Gate EP2 requires experts 0..5");
        map[t] = {0, t};
        map[t + 8] = {1, t};
        pairs[t] = {local, row.weights[local]};
        tx->routes[t] = {other, row.weights[other]};
    }
    // Same group striping and rounding as pack_routed_input; quantize only once.
    for (unsigned t = 0; t < 8; ++t)
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += QuantGroups)
            quantize_mx32<true>(full + 5120 * t + 32 * g, tx->q + 5120 * t + 32 * g, tx->s + 160 * t + g);
    pipe_sync();
    block.sync();
    if (!pe) {
        const wse::UrmaWindow notice{remote, core, id + 2, 1};
        auto event = wse::urma_submit(args, {src, dst, 0, 0, 1, sizeof(Packet), 0, 0, notice, 0, 1});
        wse::urma_wait(args, event);
        wse::urma_release(args, event);
        wse::urma_wait_notify(args, {device, core, id + 2, 1}, 0, 1);
    }
    block.sync();
    for (unsigned r = pe; r < 16; r += 4) {
        const auto &packet = tx[r / 8];
        peer::copy_bytes(q + 5120 * r, packet.q + 5120 * (r % 8), 5120);
        peer::copy_bytes(s + 160 * r, packet.s + 160 * (r % 8), 160);
        if (r >= 8) pairs[r] = packet.routes[r - 8];
    }
    pipe_sync();
    // Unlike Combine, this receive window is never overwritten within the invocation.
    if (!pe) *count = 16;
    block.sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *a = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const auto &l = *reinterpret_cast<const dsv41::gate::Layout *>(a);
    const unsigned cap = args[1], external = args[2], device = args[3], ids = args[5], pe = get_pe_id();
    const uint64_t word = args[4];
    const unsigned score = (word >> 8) & 127;
    const unsigned layer_tag = word >> 42;
    uint32_t meta[] = {unsigned(word >> 16) & 7, unsigned(word >> 19) & 127, unsigned(word >> 26) & 65535, external};
    auto peers = [&](unsigned table) {
        return reinterpret_cast<const peer::Endpoint *>(a + table);
    };
    auto source = [&](unsigned table, unsigned index) {
        return reinterpret_cast<uint8_t *>(peers(table)[index].sram);
    };
    operator_linx::invoke(args, [&] {
        auto dispatch = wse::init_group(args, ids >> 3);
        pipe_sync();
        dispatch.sync();
        if (score < 80) {
            auto barrier = wse::init_group(args, ids & 7);
            auto lane = peer::mixed_group(a + l.scores, 12288, score, 80, peers(l.score_peers), device, &barrier);
            auto *x = l.x ? a + l.x : source(l.source, 0);
            if (l.source && l.x) exchange::gather_input(pe, peers(l.source)[0], x, 1024);
            pipe_sync();
            barrier.sync();
            auto *scores = reinterpret_cast<float *>(a + l.scores);
            gate_partial(score, pe, reinterpret_cast<__bf16 *>(x), reinterpret_cast<__bf16 *>(a + l.weight), scores);
            pipe_sync();
            barrier.sync();
            gate_sum(score, pe, scores, lane, allreduce::Phase::Reduce);
            pipe_sync();
            barrier.sync();
            gate_sum(score, pe, scores, lane, allreduce::Phase::Gather);
            pipe_sync();
            barrier.sync();
            gate_select(
                score, pe, scores, reinterpret_cast<float *>(a + l.bias),
                reinterpret_cast<Selection *>(a + l.selection),
                reinterpret_cast<gate_math::RadixScratch *>(a + l.scratch)
            );
        }
        pipe_sync();
        dispatch.sync();
        auto *q = a + l.dispatch;
        auto *s = meta[0] ? q + cap * 5120 : q;
        auto *count = reinterpret_cast<uint64_t *>(meta[0] ? s + cap * 160 : q);
        auto *map = reinterpret_cast<Origin *>(count + 1);
        auto *full = reinterpret_cast<__bf16 *>(a + l.full);
        if (meta[0] && !meta[1]) {
            exchange::gather_rows(
                pe, 8, 80, exchange::UniformColumns{128},
                [&](unsigned i, uint64_t) {
                    return source(l.x_peers, i);
                },
                a + l.full
            );
            if (meta[0] != 4)
                exchange::gather_rows(
                    pe, 1, 8, exchange::UniformColumns{48},
                    [&](unsigned i, uint64_t) {
                        return source(l.selection_peers, i);
                    },
                    a + l.selected
                );
        }
        pipe_sync();
        dispatch.sync();
        if (meta[0] && meta[0] != 4 && !meta[1]) {
            auto *selected = reinterpret_cast<Selection *>(a + l.selected);
            auto *pairs = reinterpret_cast<Pair *>(a + l.pair);
            if (layer_tag) {
                auto *tx = reinterpret_cast<Packet *>(a + frame.nbytes() - dsv41::gate::ExchangeBytes);
                dispatch_ep2(args, pe, meta[0] - 1, layer_tag - 1, tx, selected, full, q, s, map, pairs, count);
            } else {
                if (!pe) gate_route(cap, meta, selected, map, pairs, reinterpret_cast<Origin *>(a + l.requests), count);
                pipe_sync();
                wse::init_block_group(args).sync();
                pack_routed_input(pe, meta, count, map, q, s, a + l.external_q, a + l.external_s, full);
            }
            peer::zero_bytes(map + *count, (cap - *count) * 8, pe);
            peer::zero_bytes(a + l.pair + *count * 8, (cap - *count) * 8, pe);
            peer::zero_bytes(q + *count * 5120, (cap - *count) * 5120, pe);
            peer::zero_bytes(s + *count * 160, (cap - *count) * 160, pe);
        }
        pipe_sync();
        dispatch.sync();
        if (meta[1]) {
            if (meta[0] == 4) {
                exchange::gather_input(pe, peers(l.shared)[0], a + l.full, 81920);
            } else exchange::gather_input(pe, peers(l.root)[0], q, 8 + cap * 5288);
        }
        pipe_sync();
        dispatch.sync();
        if (meta[0] == 4) {
            pack_shared_input(pe, meta, count, map, full, q, s);
        }
    });
}
