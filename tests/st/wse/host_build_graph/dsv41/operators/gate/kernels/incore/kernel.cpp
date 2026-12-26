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
#include <algorithm>
#include <array>
#include <cstring>
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "../orchestration/layout.h"
#include "../../../../common/peer.h"
#include "../../../../common/mx_quant.h"
#include "../../../../common/linx_core_context.h"
#include "select_six.h"

namespace {
using namespace pto;

struct Selection {
    int32_t ids[6];
    float weights[6];
};

struct Origin {
    uint32_t rank, token;
};

struct Pair {
    int32_t choice;
    float weight;
};

int choice(const Selection &s, unsigned expert) {
    for (int j = 0; j < 6; ++j)
        if (s.ids[j] == int(expert)) return j;
    return -1;
}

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

void gate_partial(unsigned rank, unsigned pe, __bf16 *x_input, __bf16 *weight, float *scores) {
    if (rank >= 80) return;
    for (unsigned n = 96 * pe; n < 96 * (pe + 1); n += 16) {
        CubeTileM32<__bf16, 8, 64> x;
        CubeTileN8<__bf16, 64, 16> w;
        CubeAccumulatorM32<float, 8, 16> acc;
        global_tensor<__bf16, RowMajor<8, 64>> src(x_input);
        global_tensor<__bf16, RowMajor<64, 384>> wt(weight + n);
        global_tensor<float, RowMajor<8, 384>> logits(scores + n);
        TLOAD(x, src);
        TLOAD(w, wt);
        TMATMUL(acc, x, w);
        TSTORE(logits, acc);
    }
}

void gate_select(
    unsigned rank, unsigned pe, float *score_table, float *bias, Selection *selection, gate_math::RadixScratch *scratch
) {
    if (rank >= 8) return;
    float *scores = score_table + 384 * rank;
    auto &s = *selection;
    auto &rs = *scratch;
    gate_math::select_six_radix(scores, bias, s.ids, s.weights, rs, pe);
}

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
    for (unsigned t = 0; t < 8 && slot < 3; ++t) {
        int index = choice(ids[t], slot);
        if (local[t] || index < 0) continue;
        if (count >= capacity) __builtin_trap();
        origins[count] = {0, t};
        pairs[count++] = {index, ids[t].weights[index]};
    }
    *count_output = count;
}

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
                std::memcpy(q, external_q + 5120 * row + 32 * g, 32 * QuantGroups);
                std::memcpy(s, external_s + 160 * row + g, QuantGroups);
            } else {
#if defined(DSV41_GATE_RECIPES_DISPATCH)
                quantize_mx32<true>(x_full + 5120 * tag.token + 32 * g, q, s);
#else
                quantize_mx32(x_full + 5120 * tag.token + 32 * g, q, s);
#endif
            }
        }
    }
}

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

static_assert(sizeof(gate_math::RadixScratch) == 6464);

namespace {
struct ScoreAllReduce {
    std::array<uint32_t, 80> indices;
    std::array<wse::CollectiveBuffer, 80> buffers;
};

struct GateStage3 {
    uint32_t in_x_gather;
    uint32_t x_gather_n;
    uint32_t is_slot_root;
    uint32_t in_sel_gather;
    uint32_t is_sel_hub;
    uint32_t in_sel_bcast;
    uint32_t sel_bcast_n;
    uint32_t sel_gd_off;
    uint32_t sel_bs_off;
    uint8_t x_score_map[80];
    uint8_t sel_tok_map[8];
    std::array<uint32_t, 21> xg_indices;
    std::array<wse::CollectiveBuffer, 21> xg_buffers;
    std::array<uint32_t, 4> xag_indices;
    std::array<wse::CollectiveBuffer, 4> xag_buffers;
    std::array<uint32_t, 8> sg_indices;
    std::array<wse::CollectiveBuffer, 8> sg_buffers;
    std::array<uint32_t, 4> sb_indices;
    std::array<wse::CollectiveBuffer, 4> sb_buffers;
};
static_assert(sizeof(GateStage3) == 1456);

struct SlotBcast {
    uint32_t size;
    uint32_t payload;
    std::array<uint32_t, 36> indices;
    std::array<wse::CollectiveBuffer, 36> buffers;
};
static_assert(sizeof(SlotBcast) == 1304);

void exchange_120(const int64_t *args, wse::Group group, const uint8_t *plan_bytes) {
    if (get_pe_id() != 0) return;
    static constexpr auto indices = [] {
        std::array<uint32_t, 120> ranks{};
        for (unsigned i = 0; i < 120; ++i)
            ranks[i] = 4 * i;
        return ranks;
    }();
    const auto *plan = reinterpret_cast<const uint32_t *>(plan_bytes);
    const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + 3);
    wse::alltoallv(args, dsv41::collective_group(group, indices), sends, plan[0], {plan[1], plan[2]});
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *a = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const auto &l = *reinterpret_cast<const dsv41::gate::Layout *>(a);
    const unsigned cap = args[1], external = args[2], ids = args[5], pe = get_pe_id();
    const uint64_t word = args[4];
    const unsigned score = (word >> 8) & 127;
    uint32_t meta[] = {unsigned(word >> 16) & 7, unsigned(word >> 19) & 127, unsigned(word >> 26), external};
    auto source = [&](unsigned table, unsigned index) {
        return reinterpret_cast<uint8_t *>(reinterpret_cast<const peer::Endpoint *>(a + table)[index].sram);
    };
    operator_linx::invoke(args, [&] {
        auto dispatch = wse::init_group(args, ids >> 3);
        auto block = wse::init_block_group(args);
        pipe_sync();
        dispatch.sync();
        if (l.input_plan) {
            exchange_120(args, dispatch, a + l.input_plan);
            block.sync();
        }
        if (score < 80) {
            auto *x = l.x ? a + l.x : source(l.source, 0);
            auto *scores = reinterpret_cast<float *>(a + l.scores);
            gate_partial(score, pe, reinterpret_cast<__bf16 *>(x), reinterpret_cast<__bf16 *>(a + l.weight), scores);
            pipe_sync();
            block.sync();
            auto *ar_src = reinterpret_cast<double *>(a + l.score_comm + 24576u);
            for (unsigned idx = 768u * pe; idx < 768u * (pe + 1u); ++idx)
                ar_src[idx] = static_cast<double>(scores[idx]);
            pipe_sync();
            block.sync();
            if (pe == 0) {
                const auto &ar = *reinterpret_cast<const ScoreAllReduce *>(a + l.score_lanes);
                wse::allreduce<double>(
                    args, dsv41::collective_group(dispatch, ar.indices), ar.buffers, 24576u, wse::ReduceOp::SUM
                );
            }
            pipe_sync();
            block.sync();
            if (score < 8) {
                const auto *ar_dst = reinterpret_cast<const double *>(a + l.score_comm);
                for (unsigned idx = 768u * pe; idx < 768u * (pe + 1u); ++idx)
                    scores[idx] = static_cast<float>(ar_dst[idx]);
                pipe_sync();
                block.sync();
                gate_select(
                    score, pe, scores, reinterpret_cast<float *>(a + l.bias),
                    reinterpret_cast<Selection *>(a + l.selection),
                    reinterpret_cast<gate_math::RadixScratch *>(a + l.scratch)
                );
                pipe_sync();
                block.sync();
            }
        }
        if (l.x_lanes) {
            const auto &s3 = *reinterpret_cast<const GateStage3 *>(a + l.x_lanes);
            if (pe == 0) {
                if (s3.in_x_gather) {
                    if (s3.x_gather_n == 20) {
                        std::array<uint32_t, 20> idx{};
                        std::array<wse::CollectiveBuffer, 20> buf{};
                        for (unsigned i = 0; i < 20; ++i) {
                            idx[i] = s3.xg_indices[i];
                            buf[i] = s3.xg_buffers[i];
                        }
                        wse::gather(args, dsv41::collective_group(dispatch, idx), buf, 1024u);
                    } else {
                        wse::gather(args, dsv41::collective_group(dispatch, s3.xg_indices), s3.xg_buffers, 1024u);
                    }
                }
                if (s3.is_slot_root) {
                    wse::allgather(args, dsv41::collective_group(dispatch, s3.xag_indices), s3.xag_buffers, 20480u);
                }
                if (s3.in_sel_gather) {
                    wse::gather(args, dsv41::collective_group(dispatch, s3.sg_indices), s3.sg_buffers, 48u);
                }
                if (s3.is_sel_hub) {
                    pipe_sync();
                    const auto *gd = a + s3.sel_gd_off;
                    auto *bs = a + s3.sel_bs_off;
                    for (unsigned g = 0; g < 8; ++g) {
                        std::memcpy(bs + unsigned(s3.sel_tok_map[g]) * 48u, gd + g * 48u, 48u);
                    }
                    pipe_sync();
                }
                if (s3.in_sel_bcast) {
                    if (s3.sel_bcast_n == 3) {
                        std::array<uint32_t, 3> idx{};
                        std::array<wse::CollectiveBuffer, 3> buf{};
                        for (unsigned i = 0; i < 3; ++i) {
                            idx[i] = s3.sb_indices[i];
                            buf[i] = s3.sb_buffers[i];
                        }
                        wse::broadcast(args, dsv41::collective_group(dispatch, idx), buf, 384u);
                    } else {
                        wse::broadcast(args, dsv41::collective_group(dispatch, s3.sb_indices), s3.sb_buffers, 384u);
                    }
                }
            }
            pipe_sync();
            block.sync();
            if (meta[0] && !meta[1]) {
                for (unsigned t = 2 * pe; t < 2 * pe + 2; ++t) {
                    for (unsigned slot = 0; slot < 80; ++slot) {
                        const unsigned col_idx = s3.x_score_map[slot];
                        std::memcpy(
                            a + l.full + t * 10240u + col_idx * 128u, a + l.x_stage + slot * 1024u + t * 128u, 128u
                        );
                    }
                }
                pipe_sync();
                block.sync();
            }
        }
        auto *q = a + l.dispatch;
        auto *s = meta[0] ? q + cap * 5120 : q;
        auto *count = reinterpret_cast<uint64_t *>(meta[0] ? s + cap * 160 : q);
        auto *map = reinterpret_cast<Origin *>(count + 1);
        auto *full = reinterpret_cast<__bf16 *>(a + l.full);
        auto run_slot_bcast = [&] {
            if (pe != 0) return;
            const auto &sb = *reinterpret_cast<const SlotBcast *>(a + l.slot_lanes);
            if (sb.size == 24) {
                std::array<uint32_t, 24> idx{};
                std::array<wse::CollectiveBuffer, 24> buf{};
                for (unsigned i = 0; i < 24; ++i) {
                    idx[i] = sb.indices[i];
                    buf[i] = sb.buffers[i];
                }
                wse::broadcast(args, dsv41::collective_group(dispatch, idx), buf, sb.payload);
            } else {
                wse::broadcast(args, dsv41::collective_group(dispatch, sb.indices), sb.buffers, sb.payload);
            }
        };
        if (meta[0] && meta[0] != 4) {
            if (!meta[1]) {
                auto *q_src = a + l.dispatch_src;
                auto *s_src = q_src + cap * 5120;
                auto *count_src = reinterpret_cast<uint64_t *>(s_src + cap * 160);
                auto *map_src = reinterpret_cast<Origin *>(count_src + 1);
                if (!pe)
                    gate_route(
                        cap, meta, reinterpret_cast<Selection *>(a + l.selected), map_src,
                        reinterpret_cast<Pair *>(a + l.pair), reinterpret_cast<Origin *>(a + l.requests), count_src
                    );
                pipe_sync();
                block.sync();
                peer::zero_bytes(map_src + *count_src, (cap - *count_src) * 8, pe);
                peer::zero_bytes(a + l.pair + *count_src * 8, (cap - *count_src) * 8, pe);
                pack_routed_input(pe, meta, count_src, map_src, q_src, s_src, a + l.external_q, a + l.external_s, full);
                peer::zero_bytes(q_src + *count_src * 5120, (cap - *count_src) * 5120, pe);
                peer::zero_bytes(s_src + *count_src * 160, (cap - *count_src) * 160, pe);
                pipe_sync();
                block.sync();
            }
            run_slot_bcast();
            pipe_sync();
            block.sync();
        } else if (meta[0] == 4) {
            run_slot_bcast();
            pipe_sync();
            block.sync();
            pack_shared_input(pe, meta, count, map, full, q, s);
            pipe_sync();
        }
    });
}
