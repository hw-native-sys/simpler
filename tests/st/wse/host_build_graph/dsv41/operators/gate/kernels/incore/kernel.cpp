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
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "../../../../common/ep2_exchange.h"

#include "../../../../common/peer.h"
#include "../../../../common/linx_core_context.h"
#include "select_topk.h"
#include "gate_math.h"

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

}  // namespace

// Stage 39, gate_sum: reduces 80 K-slice partial sums into complete logits[8,384].

// Stage 40, gate_select: each query root computes sqrtsoftplus + top-6.
// Each of 8 query roots (ranks 0..7) selects 6 experts from 384 scores.
//
// Active implementation: bucket radix-select with 4 cooperating PEs (select_radix):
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
    gate_math::select_radix<384, 6>(scores, bias, s.ids, s.weights, rs, pe);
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
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += gate_math::QuantGroups) {
            auto *q = packed_q + 5120 * r + 32 * g;
            auto *s = packed_s + 160 * r + g;
            if (tag.rank) {
                // Remote rows retain their exchanged FP8 codes and E8M0 scales.
                peer::copy_bytes(q, external_q + 5120 * row + 32 * g, 32 * gate_math::QuantGroups);
                peer::copy_bytes(s, external_s + 160 * row + g, gate_math::QuantGroups);
            } else {
                // Local rows quantize their BF16 input to FP8 E4M3 and E8M0.
                // Recipes routing-v2 rounds the MX32 E8M0 scale up for local routed rows.
                // The shared slot keeps OCP and cross-rank requests copy prequantized FP8
                // codes and scales.
                gate_math::quantize_mx32<true>(x_full + 5120 * tag.token + 32 * g, q, s);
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
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += gate_math::QuantGroups)
            gate_math::quantize_mx32(x_full + 5120 * t + 32 * g, input_q + 5120 * r + 32 * g, input_s + 160 * r + g);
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
    int64_t *args, unsigned pe, unsigned slot, Packet *tx, Selection *selected, __bf16 *full, uint8_t *q, uint8_t *s,
    Origin *map, Pair *pairs, uint64_t *count
) {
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
        for (unsigned g = 40 * pe; g < 40 * (pe + 1); g += gate_math::QuantGroups)
            gate_math::quantize_mx32<true>(full + 5120 * t + 32 * g, tx->q + 5120 * t + 32 * g, tx->s + 160 * t + g);
    pipe_sync();
    block.sync();
    if (!pe) {
        const unsigned peer_rank = uint64_t(args[2]) >> 32;
        const uint64_t local_tx = args[6], remote_tx = args[7];
        // Each layer owns a fresh counter and receives exactly one packet per routed root.
        dsv41::ep2::exchange(
            args, peer_rank, local_tx, remote_tx, sizeof(Packet), sizeof(Packet), dsv41::gate::ReadyOffset, 1
        );
    }
    block.sync();
    for (unsigned r = pe; r < 16; r += 4) {
        const auto &packet = tx[r / 8];
        peer::copy_bytes(q + 5120 * r, packet.q + 5120 * (r % 8), 5120);
        peer::copy_bytes(s + 160 * r, packet.s + 160 * (r % 8), 160);
        if (r >= 8) pairs[r] = packet.routes[r - 8];
    }
    pipe_sync();
    // Unlike Combine, this receive buffer is never overwritten within the invocation.
    if (!pe) *count = 16;
    block.sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const unsigned cap = args[1], external = args[2], ids = args[5], pe = get_pe_id();
    const uint32_t device = static_cast<uint32_t>(args[3]);
    const uint64_t word = args[4];
    const unsigned score = (word >> 8) & 127;
    const unsigned ext_count = static_cast<unsigned>(word >> 48);
    if (ext_count) {
        if (!pe) {
            const uint32_t local_core = static_cast<uint32_t>((word >> 40) & 0xffu);
            for (unsigned i = 0; i < ext_count; ++i) {
                const uint64_t w0 = static_cast<uint64_t>(args[6 + 2 * i]);
                const uint64_t w1 = static_cast<uint64_t>(args[7 + 2 * i]);
                wse::CollectiveGroup<2> pair{
                    0u, {{{device, local_core}, {device, static_cast<uint32_t>((w1 >> 32) & 0xffu)}}}
                };
                const wse::AllToAllVSend send{
                    1u, static_cast<uint32_t>(w0), static_cast<uint32_t>(w0 >> 32), static_cast<uint32_t>(w1 >> 40),
                    static_cast<uint32_t>(w1)
                };
                wse::alltoallv(args, pair, &send, 1u, {});
            }
        }
        pipe_sync();
        return;
    }
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *a = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const auto &l = *reinterpret_cast<const dsv41::gate::Layout *>(a);
    const unsigned layer_tag = word >> 42;
    uint32_t meta[] = {unsigned(word >> 16) & 7, unsigned(word >> 19) & 127, unsigned(word >> 26) & 65535, external};
    struct PeerSend {
        uint32_t dst_core, src_off, dst_off, bytes, notify_off;
    };
    struct InputPhase {
        uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
    };
    auto *ws = a + l.workspace;
    const auto &hdr = *reinterpret_cast<const dsv41::gate::CommHeader *>(ws + dsv41::gate::HeaderOff);
    auto transfer_input = [&]() {
        if (!pe) {
            const auto *plan = ws + dsv41::gate::InputPlanOff;
            const auto &in = *reinterpret_cast<const InputPhase *>(plan);
            const auto *sends = reinterpret_cast<const PeerSend *>(plan + sizeof(InputPhase));
            for (unsigned i = 0; i < in.send_count; ++i) {
                wse::CollectiveGroup<2> pair{0u, {{{hdr.device, hdr.local_core}, {hdr.device, sends[i].dst_core}}}};
                const wse::AllToAllVSend s{1u, sends[i].src_off, sends[i].dst_off, sends[i].bytes, sends[i].notify_off};
                wse::alltoallv(args, pair, &s, 1u, {});
            }
            if (in.has_recv) {
                wse::CollectiveGroup<2> pair{1u, {{{hdr.device, in.recv_src_core}, {hdr.device, hdr.local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {in.recv_notify_off, in.recv_bytes});
            }
        }
        pipe_sync();
        wse::init_group(args, ids >> 3).sync();
    };
    auto transfer_collect = [&]() {
        using namespace dsv41::gate;
        auto dispatch = wse::init_group(args, ids >> 3);
        for (unsigned g = 0; g < 4; ++g) {
            if (!pe && (hdr.hidden_gather_mask & (1u << g))) {
                const uint8_t *tbl = ws + HiddenGatherTblBase + g * HiddenGatherTblStride;
                if (hdr.hidden_gather_n[g] == 20u) {
                    const auto &t = *reinterpret_cast<const Table<20> *>(tbl);
                    wse::gather(args, t.group, t.buffers, HiddenChunkBytes);
                } else {
                    const auto &t = *reinterpret_cast<const Table<21> *>(tbl);
                    wse::gather(args, t.group, t.buffers, HiddenChunkBytes);
                }
            }
            pipe_sync();
            dispatch.sync();
        }
        if (hdr.hidden_rep_slot) {
            if (!pe) {
                const auto *perm = ws + PermOff;
                for (unsigned local = 0; local < 20; ++local)
                    peer::copy_bytes(
                        ws + HiddenRetSrcOff + local * HiddenChunkBytes,
                        ws + HiddenGatherDstOff + perm[local] * HiddenChunkBytes, HiddenChunkBytes
                    );
                pipe_sync();
                const auto &ag = *reinterpret_cast<const Table<4> *>(ws + HiddenAgTblOff);
                wse::allgather(args, ag.group, ag.buffers, HiddenRetBytes);
                pipe_sync();
                for (unsigned g = 0; g < 4; ++g) {
                    for (unsigned k = 0; k < 20; ++k) {
                        const unsigned shard = g * 20u + k;
                        for (unsigned row = 0; row < 8; ++row) {
                            peer::copy_bytes(
                                a + l.full + (row * 80u + shard) * 128u,
                                ws + HiddenAgDstOff + shard * HiddenChunkBytes + row * 128u, 128u
                            );
                        }
                    }
                }
            }
        }
        pipe_sync();
        dispatch.sync();
        if (!pe && hdr.sel_gather_n) {
            const uint8_t *tbl = ws + SelGatherTblOff;
            if (hdr.sel_gather_n == 8u) {
                const auto &t = *reinterpret_cast<const Table<8> *>(tbl);
                wse::gather(args, t.group, t.buffers, SelBytes);
            } else {
                const auto &t = *reinterpret_cast<const Table<9> *>(tbl);
                wse::gather(args, t.group, t.buffers, SelBytes);
            }
        }
        pipe_sync();
        dispatch.sync();
        if (!pe && hdr.sel_is_root) {
            const auto *perm = ws + PermOff + 32;
            for (unsigned i = 0; i < 8; ++i)
                peer::copy_bytes(
                    ws + SelBcastSrcOff + i * SelBytes, ws + SelGatherDstOff + perm[i] * SelBytes, SelBytes
                );
            pipe_sync();
        }
        if (!pe && meta[0] >= 1 && meta[0] <= 3 && hdr.is_slot_root) {
            const auto &sb = *reinterpret_cast<const Table<3> *>(ws + SelBcastTblOff);
            wse::broadcast(args, sb.group, sb.buffers, SelFullBytes);
        }
        pipe_sync();
        dispatch.sync();
    };
    auto transfer_dispatch = [&]() {
        using namespace dsv41::gate;
        if (!pe && hdr.disp_bcast_n) {
            if (hdr.is_slot_root) {
                uint8_t *field = a + (meta[0] == 4 ? l.full : l.dispatch);
                peer::copy_bytes(ws + DispBcastSrcOff, field, hdr.disp_bcast_bytes);
                pipe_sync();
            }
            const uint8_t *tbl = ws + DispBcastTblOff;
            if (hdr.disp_bcast_n == 24u) {
                const auto &t = *reinterpret_cast<const Table<24> *>(tbl);
                wse::broadcast(args, t.group, t.buffers, hdr.disp_bcast_bytes);
            } else {
                const auto &t = *reinterpret_cast<const Table<36> *>(tbl);
                wse::broadcast(args, t.group, t.buffers, hdr.disp_bcast_bytes);
            }
        }
        pipe_sync();
        wse::init_group(args, ids >> 3).sync();
    };
    operator_linx::invoke(args, [&] {
        auto dispatch = wse::init_group(args, ids >> 3);
        pipe_sync();
        dispatch.sync();
        transfer_input();
        if (score < 80) {
            auto barrier = wse::init_group(args, ids & 7);
            auto *x = l.x ? a + l.x :
                            reinterpret_cast<uint8_t *>(reinterpret_cast<const peer::Endpoint *>(a + l.source)->sram);
            pipe_sync();
            barrier.sync();
            auto *scores = reinterpret_cast<float *>(a + l.scores);
            gate_math::gate_partial<384>(
                score, pe, reinterpret_cast<__bf16 *>(x), reinterpret_cast<__bf16 *>(a + l.weight), scores
            );
            pipe_sync();
            barrier.sync();
            if (!pe) {
                const auto *group_tbl = reinterpret_cast<const wse::CollectiveGroup<80> *>(a + l.collective_table);
                const auto *bufs = reinterpret_cast<const std::array<wse::CollectiveBuffer, 80> *>(group_tbl + 1);
                wse::allreduce<float>(args, *group_tbl, *bufs, 12288, wse::ReduceOp::SUM);
            }
            pipe_sync();
            barrier.sync();
            gate_select(
                score, pe, reinterpret_cast<float *>(a + l.reduced), reinterpret_cast<float *>(a + l.bias),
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
        transfer_collect();
        if (meta[0] && meta[0] != 4 && !meta[1]) {
            auto *selected = reinterpret_cast<Selection *>(a + l.selected);
            auto *pairs = reinterpret_cast<Pair *>(a + l.pair);
            if (layer_tag) {
                auto *tx = reinterpret_cast<Packet *>(a + frame.nbytes() - dsv41::gate::ExchangeBytes);
                dispatch_ep2(args, pe, meta[0] - 1, tx, selected, full, q, s, map, pairs, count);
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
        transfer_dispatch();
        if (meta[0] == 4) {
            pack_shared_input(pe, meta, count, map, full, q, s);
        }
    });
}
