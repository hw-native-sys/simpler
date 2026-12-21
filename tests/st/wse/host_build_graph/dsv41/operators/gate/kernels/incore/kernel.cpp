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
    for (unsigned r = 0; r < *count; ++r) {
        auto tag = map[r];
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += QuantGroups) {
            auto *q = packed_q + 5120 * r + 32 * g;
            auto *s = packed_s + 160 * r + g;
            if (tag.rank) {
                // Remote rows retain their exchanged FP8 codes and E8M0 scales.
                unsigned row = 8 * tag.rank + tag.token;
                exchange::copy_bytes(q, external_q + 5120 * row + 32 * g, 32 * QuantGroups);
                exchange::copy_bytes(s, external_s + 160 * row + g, QuantGroups);
            } else {
                // Local rows quantize their BF16 input to FP8 E4M3 and E8M0.
#if defined(DSV41_GATE_RECIPES_DISPATCH)
                // Recipes routing-v2 rounds the MX32 E8M0 scale up for local routed rows.
                // The shared slot keeps OCP and cross-rank requests copy prequantized FP8
                // codes and scales.
                quantize_mx32<true>(x_full + 5120 * tag.token + 32 * g, q, s);
#else
                quantize_mx32(x_full + 5120 * tag.token + 32 * g, q, s);
#endif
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

#include "../../../../common/exchange/segments.cpp"
#include "../orchestration/layout.h"
namespace {
uint8_t *operand_pointer(int64_t value) {
    const auto &t = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<uint8_t *>(t.buffer.addr + t.start_offset * get_element_size(t.dtype));
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = operand_pointer(args[0]);
    const unsigned cap = args[11], external = args[12], rank = args[13], device = args[14], role = args[15],
                   ids = args[16], pe = get_pe_id();
    dsv41::gate::Layout layout(cap);
    auto at = [&](unsigned field) {
        return arena + layout.offset[field];
    };
    uint32_t meta[] = {role & 7, (role >> 3) & 127, role >> 10, external};
    operator_linx::invoke(args, [&] {
        if (rank < 80) {
            auto barrier = wse::init_group(args, ids & 7);
            auto lane = peer::mixed_group(
                at(dsv41::gate::Scores), layout.size[dsv41::gate::Scores], rank, 80,
                reinterpret_cast<const peer::Endpoint *>(operand_pointer(args[1])), device, &barrier
            );
            peer::copy_tensor(*reinterpret_cast<const Tensor *>(args[5]), at(dsv41::gate::X), pe);
            pipe_sync();
            barrier.sync();
            gate_partial(
                rank, pe, reinterpret_cast<__bf16 *>(at(dsv41::gate::X)),
                reinterpret_cast<__bf16 *>(operand_pointer(args[6])), reinterpret_cast<float *>(at(dsv41::gate::Scores))
            );
            pipe_sync();
            barrier.sync();
            gate_sum(rank, pe, reinterpret_cast<float *>(at(dsv41::gate::Scores)), lane, allreduce::Phase::Reduce);
            pipe_sync();
            barrier.sync();
            gate_sum(rank, pe, reinterpret_cast<float *>(at(dsv41::gate::Scores)), lane, allreduce::Phase::Gather);
            pipe_sync();
            barrier.sync();
            gate_select(
                rank, pe, reinterpret_cast<float *>(at(dsv41::gate::Scores)),
                reinterpret_cast<float *>(operand_pointer(args[7])),
                reinterpret_cast<::Selection *>(at(dsv41::gate::SelectionField)),
                reinterpret_cast<gate_math::RadixScratch *>(at(dsv41::gate::Scratch))
            );
        }
        // Dispatch spans all 120 owners. The root gather addresses its own 91-member peer table.
        auto dispatch = wse::init_group(args, (ids >> 3) & 7);
        pipe_sync();
        dispatch.sync();
        if (rank < 91) {
            const auto *x = reinterpret_cast<const peer::Endpoint *>(operand_pointer(args[2]));
            const auto *selection = reinterpret_cast<const peer::Endpoint *>(operand_pointer(args[3]));
            peer_regions::Region regions[171];
            for (unsigned i = 0; i < 80; ++i)
                regions[i] = {x[i].sram, 0, 1024, layout.offset[dsv41::gate::X], i, x[i].device_id, x[i].core_id, 1};
            for (unsigned i = 0; i < 91; ++i)
                regions[80 + i] = {
                    selection[i].sram,    0, 48, layout.offset[dsv41::gate::SelectionField], i, selection[i].device_id,
                    selection[i].core_id, 1
                };
            peer_regions::Group lane{arena, rank, 91, 171, device, regions, nullptr};
            exchange::Segment spans[8 * 81];
            unsigned count = 0;
            if (meta[0] && !meta[1])
                for (unsigned token = 0; token < 8; ++token) {
                    spans[count++] = {
                        token, unsigned(layout.offset[dsv41::gate::SelectionField]),
                        unsigned(layout.offset[dsv41::gate::Table] + 48 * token), 48
                    };
                    for (unsigned source = 0; source < 80; ++source)
                        spans[count++] = {
                            source, unsigned(layout.offset[dsv41::gate::X] + 128 * token),
                            unsigned(layout.offset[dsv41::gate::XFull] + 2 * (5120 * token + 64 * source)), 128
                        };
                }
            exchange::gather_segments(lane, pe, spans, count, arena);
        }
        pipe_sync();
        dispatch.sync();
        if (!pe)
            gate_route(
                cap, meta, reinterpret_cast<::Selection *>(at(dsv41::gate::Table)),
                reinterpret_cast<Origin *>(at(dsv41::gate::Map)),
                reinterpret_cast<::Pair *>(at(dsv41::gate::PairField)),
                reinterpret_cast<Origin *>(operand_pointer(args[8])),
                reinterpret_cast<uint64_t *>(at(dsv41::gate::Count))
            );
        pipe_sync();
        wse::init_block_group(args).sync();
        // Slot roots publish full capacity. Inactive ranks expose empty resident views.
        auto pad = [&](dsv41::gate::Field field, uint64_t rows, unsigned width) {
            peer::zero_bytes(at(field) + rows * width, (cap - rows) * width, pe);
        };
        auto *rows = reinterpret_cast<uint64_t *>(at(dsv41::gate::Count));
        if (!meta[1]) {
            if (!meta[0] && !pe) *rows = 0;
            const auto used = meta[0] ? *rows : 0;
            pad(dsv41::gate::Map, used, 8);
            pad(dsv41::gate::PairField, used, 8);
            if (meta[0] != 4) {
                pad(dsv41::gate::InputQ, used, 5120);
                pad(dsv41::gate::InputS, used, 160);
            }
        }
        pack_routed_input(
            pe, meta, reinterpret_cast<uint64_t *>(at(dsv41::gate::Count)),
            reinterpret_cast<Origin *>(at(dsv41::gate::Map)), at(dsv41::gate::InputQ), at(dsv41::gate::InputS),
            operand_pointer(args[9]), operand_pointer(args[10]), reinterpret_cast<__bf16 *>(at(dsv41::gate::XFull))
        );
        {
            auto lane = peer::mixed_group(
                arena, layout.bytes, rank, 120, reinterpret_cast<const peer::Endpoint *>(operand_pointer(args[4])),
                device
            );
            exchange::Segment spans[5];
            unsigned count = 0;
            if (meta[0]) {
                const unsigned slot = meta[0] - 1, root = slot == 3 ? 90 : 30 * slot;
                if (rank != root)
                    for (unsigned field : {dsv41::gate::Count, dsv41::gate::Map, dsv41::gate::PairField})
                        spans[count++] = {
                            root, unsigned(layout.offset[field]), unsigned(layout.offset[field]),
                            unsigned(layout.size[field])
                        };
                if (slot < 3 && rank != root) {
                    spans[count++] = {
                        root, unsigned(layout.offset[dsv41::gate::InputQ]),
                        unsigned(layout.offset[dsv41::gate::InputQ]), unsigned(layout.size[dsv41::gate::InputQ])
                    };
                    spans[count++] = {
                        root, unsigned(layout.offset[dsv41::gate::InputS]),
                        unsigned(layout.offset[dsv41::gate::InputS]), unsigned(layout.size[dsv41::gate::InputS])
                    };
                } else if (rank != root)
                    spans[count++] = {
                        root, unsigned(layout.offset[dsv41::gate::XFull]), unsigned(layout.offset[dsv41::gate::XFull]),
                        unsigned(layout.size[dsv41::gate::XFull])
                    };
            }
            pipe_sync();
            dispatch.sync();
            exchange::gather_segments(lane, pe, spans, count, arena);
            pipe_sync();
            dispatch.sync();
        }
        if (meta[0] == 4) {
            pad(dsv41::gate::InputQ, *rows, 5120);
            pad(dsv41::gate::InputS, *rows, 160);
        }
        pack_shared_input(
            pe, meta, reinterpret_cast<uint64_t *>(at(dsv41::gate::Count)),
            reinterpret_cast<Origin *>(at(dsv41::gate::Map)), reinterpret_cast<__bf16 *>(at(dsv41::gate::XFull)),
            at(dsv41::gate::InputQ), at(dsv41::gate::InputS)
        );
    });
}
