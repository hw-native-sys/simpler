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
#include "../../../../common/exchange/indexed_rows.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include "top_indices.h"
namespace {
using namespace index120;
using namespace pto;
using BF = __bf16;
inline uint16_t rounded(float f) {
    unsigned b = __builtin_bit_cast(unsigned, f);
    return (b + 0x7fffu + ((b >> 16) & 1)) >> 16;
}
inline float expanded(uint16_t b) { return __builtin_bit_cast(float, uint32_t(b) << 16); }
using E8 = __fp8_e8m0;
using F4 = __fp4_e2m1x2;
void prepare_scan_history(
    unsigned stripe, unsigned pe, unsigned token, unsigned visible_limit, unsigned padded, unsigned page_count,
    uint32_t *candidates, uint32_t *scan_n, uint32_t *scan_blocks, uint32_t *combined_pages, uint8_t *scan_history,
    uint64_t combined_reference, const peer::Group &lane
) {
    auto *input = candidates;
    const unsigned blocks = input[0];
    if (blocks > 2048) __builtin_trap();
    const unsigned lo = blocks * stripe / 15, count = blocks * (stripe + 1) / 15 - lo;
    if (count > padded) __builtin_trap();
    if (!pe) *scan_n = count;
    for (unsigned i = pe; i < count; i += 4) {
        unsigned block = input[1 + lo + i];
        if (8 * block >= visible_limit) __builtin_trap();
        scan_blocks[i] = block;
        auto *pages = combined_pages;
        unsigned p = 16 * pages[block / 16] + block % 16;
        auto *dst = scan_history + 544 * i;
        exchange::read_indexed_row(lane, token, combined_reference, p, 16 * page_count, 544, 544, dst);
    }
}
void score_scan_stripe(
    unsigned pe, unsigned visible_limit, uint32_t *scan_n, uint32_t *scan_blocks, uint8_t *scan_work,
    uint8_t *query_data, uint8_t *scan_history, float *weights, float *scan_scores
) {
    unsigned count = *scan_n;
    if (!count) return;
    // Keep Q on the left: product[head][position].
    constexpr unsigned Positions = 32, BlocksPerTile = Positions / 8;
    auto *work = scan_work + 8192 * pe;
    auto *aq = work, *as = aq + 2048, *codes = as + 128, *scales = codes + 2048;
    auto *result = reinterpret_cast<float *>(scales + 128);
    auto *q = query_data;
    for (unsigned h = 0; h < 32; ++h)
        for (unsigned g = 0; g < 4; ++g) {
            auto *src = q + 68 * h + 16 * g;
            exchange::copy_bytes(aq + 64 * h + 16 * g, src, 16);
            as[4 * h + g] = q[68 * h + 64 + g];
        }
    CubeTileM32<F4, 32, 128> query;
    CubeTileM32<E8, 32, 4> query_scale;
    global_tensor<F4, RowMajor<32, 128>> mq(reinterpret_cast<F4 *>(aq));
    global_tensor<E8, RowMajor<32, 4>> mqs(reinterpret_cast<E8 *>(as));
    TLOAD(query, mq);
    TLOAD(query_scale, mqs);
    using Vector = VecTileM32<float, 1, Positions>;
    using Rounded = VecTileM32<BF, 1, Positions>;
    for (unsigned group = BlocksPerTile * pe; group < count; group += BlocksPerTile * 4) {
        unsigned valid = count - group;
        if (valid > BlocksPerTile) valid = BlocksPerTile;
        // Restore the original right-hand K packing, with 32 positions per batch.
        for (unsigned j = 0; j < Positions; ++j) {
            bool present = j < valid * 8;
            auto *record = scan_history + 544 * (present ? group + j / 8 : 0);
            for (unsigned g = 0; g < 4; ++g)
                scales[4 * j + g] = present ? record[512 + 4 * (j % 8) + g] : 127;
            for (unsigned k = 0; k < 64; ++k) {
                unsigned pair = present ? record[64 * (j % 8) + k] : 0;
                auto *lo = codes + Positions * k + j / 2, *hi = lo + Positions / 2;
                if (j & 1) {
                    *lo |= (pair & 15) << 4;
                    *hi |= pair & 240;
                } else {
                    *lo = pair & 15;
                    *hi = pair >> 4;
                }
            }
        }
        CubeTileN8<F4, 128, Positions> key;
        CubeTileM32<E8, Positions, 4> key_scale;
        global_tensor<F4, RowMajor<128, Positions>> mk(reinterpret_cast<F4 *>(codes));
        global_tensor<E8, RowMajor<Positions, 4>> mks(reinterpret_cast<E8 *>(scales));
        TLOAD(key, mk);
        TLOAD(key_scale, mks);
        CubeAccumulatorM32<float, 32, Positions> product;
        TMATMUL_MX(product, query, query_scale, key, key_scale);
        // Q and K are already in registers. Reuse operand staging memory
        // for the 4096-byte product; the next batch repacks K before loading.
        auto *product_data = reinterpret_cast<float *>(work);
        global_tensor<float, RowMajor<32, Positions>> product_mem(product_data);
        TSTORE(product_mem, product);
        Vector total;
        TEXPANDS(total, 0.0f);
        for (unsigned h = 0; h < 32; ++h) {
            Rounded rounded_score, rounded_sum;
            Vector score, term, sum, next;
            Vector row;
            global_tensor<float, RowMajor<1, Positions>> row_mem(product_data + h * Positions);
            TLOAD(row, row_mem);
            TCVT(rounded_score, row);
            TCVT(score, rounded_score);
            PredicateTile<Vector> positive;
            TCMPS<CmpMode::GT>(positive, score, 0.0f);
            const float weight = expanded(rounded(weights[h]));
            TMULS(term, score, weight);
            TADD(sum, total, term);
            TCVT<LINX_RNE>(rounded_sum, sum);
            TCVT(next, rounded_sum);
            // Preserve the original conditional update and per-head BF16 rounding.
            TSEL(total, positive, next, total);
        }
        // Only final scores leave the registers. Copy valid blocks so a short
        // stripe never writes 32 positions into an 8/16-position allocation.
        global_tensor<float, RowMajor<1, Positions>> out(result);
        TSTORE(out, total);
        for (unsigned j = 0; j < valid * 8; ++j) {
            const bool visible = 8 * scan_blocks[group + j / 8] + j % 8 < visible_limit;
            scan_scores[8 * group + j] = visible ? result[j] : 0.0f;
        }
    }
}
void select_scan_stripe(
    unsigned pe, unsigned visible_limit, unsigned local_k, uint32_t *scan_n, uint32_t *scan_blocks, float *scan_scores,
    int32_t *summary
) {
    auto *packet = summary;
    unsigned n = *scan_n;
    if (pe == 0) {
        Top top{packet + 1, reinterpret_cast<float *>(packet + 1 + local_k), unsigned(local_k)};
        for (unsigned i = 0; i < n; ++i) {
            unsigned pos = 8 * scan_blocks[i];
            for (unsigned j = 0; j < 8 && pos + j < visible_limit; ++j)
                top.add(pos + j, scan_scores[8 * i + j]);
        }
        packet[0] = top.length;
    }
}
void collect_scan_summaries(
    unsigned pe, const peer::Group &lane, uint32_t *prefix, uint8_t *summary, uint8_t *received
) {
    exchange::gather_rows(lane, pe, 1, prefix, summary, received, 0);
}
void merge_scan_summaries(unsigned stripe, unsigned pe, unsigned local_k, int32_t *selected, int32_t *received) {
    if (stripe || pe != 0) return;
    constexpr unsigned cap = 512;
    auto *header = selected;
    Top top{header + 1, reinterpret_cast<float *>(header + 1 + cap), cap};
    for (unsigned stripe = 0; stripe < 15; ++stripe) {
        auto *p = received + (1 + 2 * local_k) * stripe;
        unsigned n = p[0];
        auto *ids = p + 1;
        auto *scores = reinterpret_cast<float *>(ids + local_k);
        for (unsigned i = 0; i < n; ++i)
            top.add(ids[i], scores[i]);
    }
    top.finish();
    header[0] = top.length;
}

}  // namespace

template <class T>
static T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
extern "C" void scan_and_select(int64_t *args) {
    using namespace reindex_layout;
    auto *arena = scan_tensor<uint8_t>(args[0]);
    auto *meta = reinterpret_cast<const uint64_t *>(arena);
    const unsigned start = meta[0], ratio = meta[1], padded = meta[2], local_k = meta[3], pages = meta[4],
                   token = meta[5], stripe = meta[6], device = meta[7];
    const unsigned pe = get_pe_id(), visible_limit = (start + token + 1) / ratio;
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[8] + pe);
    const auto *endpoints = scan_tensor<peer::Endpoint>(args[5]);
    auto indexed = peer::mixed_group(
        reinterpret_cast<uint8_t *>(endpoints[0].sram), endpoints[0].extent, token, 8, endpoints, device
    );
    indexed.observations = scan_tensor<peer::RouteObservation>(args[7]) + 8 * pe;
    const uint64_t *summary_bases = meta + 8;
    peer::Group lane{
        arena + summary_offset(padded), uint64_t(1 + 2 * local_k) * 4, stripe, 15, summary_bases, &barrier
    };
    auto *scan_n = reinterpret_cast<uint32_t *>(arena + COUNT);
    auto *scan_blocks = reinterpret_cast<uint32_t *>(arena + BLOCKS);
    auto *scan_history = arena + history_offset(padded);
    auto *scan_scores = reinterpret_cast<float *>(arena + scores_offset(padded));
    auto *scan_work = arena + work_offset(padded);
    auto *summary = reinterpret_cast<int32_t *>(arena + summary_offset(padded));
    auto *received = reinterpret_cast<int32_t *>(arena + received_offset(padded, local_k));
    auto *prefix = reinterpret_cast<uint32_t *>(arena + prefix_offset(padded, local_k));
    auto *selected = reinterpret_cast<int32_t *>(arena + selected_offset(padded, local_k));
    prepare_scan_history(
        stripe, pe, token, visible_limit, padded, pages, scan_tensor<uint32_t>(args[4]), scan_n, scan_blocks,
        scan_tensor<uint32_t>(args[3]), scan_history, endpoints[0].sram, indexed
    );
    block.sync();
    score_scan_stripe(
        pe, visible_limit, scan_n, scan_blocks, scan_work, scan_tensor<uint8_t>(args[1]), scan_history,
        scan_tensor<float>(args[2]), scan_scores
    );
    block.sync();
    select_scan_stripe(pe, visible_limit, local_k, scan_n, scan_blocks, scan_scores, summary);
    block.sync();
    collect_scan_summaries(
        pe, lane, prefix, reinterpret_cast<uint8_t *>(summary), reinterpret_cast<uint8_t *>(received)
    );
    if (!stripe) {
        block.sync();
        merge_scan_summaries(stripe, pe, local_k, selected, received);
    }
}
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        scan_and_select(args);
    });
}
