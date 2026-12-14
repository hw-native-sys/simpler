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
#include "../../../../common/index_qw.h"
#include "../../../../common/index_cache_tile.h"
#include "../../../../common/allreduce/inplace.h"
#include "../../../../common/peer.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
using namespace pto;
namespace L = index_qw_layout;
using BF = __bf16;
constexpr unsigned Rows = 4;
constexpr unsigned Width = 128;
constexpr unsigned Shards = 8;
constexpr unsigned GroupWidth = 32;
template <typename T>
T *at(uint64_t address) {
    return reinterpret_cast<T *>(address);
}
uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}

void project(BF *latent, BF *weight, float *partial, unsigned pe) {
    for (unsigned col = 16 * pe; col < Width; col += 64) {
        CubeTileM32<BF, Rows, 64> lhs;
        CubeTileN8<BF, 64, 16> rhs;
        CubeAccumulatorM32<float, Rows, 16> acc;
        global_tensor<BF, RowMajor<Rows, 64>> x(latent);
        global_tensor<BF, RowMajor<64, Width>> w(weight + col);
        global_tensor<float, RowMajor<Rows, Width>> out(partial + col);
        TLOAD(lhs, x);
        TLOAD(rhs, w);
        TMATMUL(acc, lhs, rhs);
        TSTORE(out, acc);
    }
}

float root(float value, float *scratch) {
    using Scalar = pto::VecTileM32<float, 1, 1>;
    global_tensor<float, RowMajor<1, 1>> mem(scratch);
    Scalar input, result;
    *scratch = value;
    TLOAD(input, mem);
    TSQRT(result, input);
    TSTORE(mem, result);
    return *reinterpret_cast<volatile float *>(scratch);
}

__attribute__((noinline)) void project_and_publish(
    uint64_t base, unsigned rank, unsigned pe, const peer::Group &lane, const wse::BlockGroup &block, unsigned phase
) {
    auto *partial = at<float>(base + L::KeyPartial);
    if (phase == 68) {
        project(at<BF>(base + L::LatentShards), at<BF>(base + L::KeyWeight), partial, pe);
        block.sync();
        peer::publish_rows(lane, partial, Rows, Width * sizeof(float), Width * sizeof(float), pe, 16 * sizeof(float));
        return;
    }
    allreduce::sum_inplace<1, Width, Width, Shards>(
        lane, {partial + Width * pe}, phase == 168 ? allreduce::Phase::Reduce : allreduce::Phase::Gather
    );
    if (phase == 168 || rank >= Rows) return;
    block.sync();
    const auto *input = partial + Width * rank + GroupWidth * pe;
    auto *sums = at<float>(base + L::KeyScratch);
    index_cache_tile::norm_partial(input, sums + pe);
    block.sync();
    const float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    const float inv = 1.f / root(total / Width + 1e-6f, sums + 32 * (pe + 1));
    auto *record = at<uint8_t>(base + L::KeyRecords);
    index_cache_tile::RoundedPairs values;
    index_cache_tile::normalize(input, at<float>(base + L::KeyGamma) + GroupWidth * pe, inv, values);
    if (pe >= 2) {
        auto pairs = reinterpret_tile<uint16_t>(values);
        index_cache_tile::PackedPairs rotated;
        index_cache_tile::rotate_pairs(pairs, rotated, at<float>(base + L::KeyRotation) + 64 * rank + 32 * (pe - 2));
        auto rounded = reinterpret_tile<BF>(rotated);
        index_cache_tile::quantize_index_group(rounded, record + 16 * pe, record[64 + pe]);
    } else {
        index_cache_tile::quantize_index_group(values, record + 16 * pe, record[64 + pe]);
    }
    block.sync();
}
}  // namespace

extern "C" void prepare_c2_index(int64_t *args) {
    auto *local = bytes(args[0]);
    const uint64_t base = reinterpret_cast<uint64_t>(local);
    const unsigned rank = args[2], phase = args[3], device = args[4], query = args[5], pe = get_pe_id();
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(local + L::Endpoints);
    if (phase == 68) {
        auto owners = peer::mixed_group(local, L::ArenaBytes, rank, 120, endpoints, device);
        owners.observations = reinterpret_cast<peer::RouteObservation *>(local + L::ScanObservations) + pe * 80;
        dsv41::index_qw::quantize_scan<BF>(
            at<float>(base + L::Query), at<float>(base + L::Weight), at<uint8_t>(base + L::Codes),
            at<BF>(base + L::ScaledWeights), query, pe, owners
        );
    }
    if (rank < Shards) {
        auto lane = peer::mixed_group(local, L::ArenaBytes, rank, Shards, endpoints, device);
        lane.observations = reinterpret_cast<peer::RouteObservation *>(local + L::KeyObservations) + pe * Shards;
        auto block = wse::init_block_group(args);
        project_and_publish(base, rank, pe, lane, block, phase);
    }
}
extern "C" void kernel_entry(int64_t *args) { prepare_c2_index(args); }
