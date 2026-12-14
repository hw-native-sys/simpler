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
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
namespace L = index_qw_layout;
uint8_t *bytes(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace

extern "C" void project_rotate_sum_index_qw(int64_t *args) {
    auto *base = bytes(args[0]);
    const unsigned owner = args[2], phase = args[3], device = args[4], pe = get_pe_id();
    auto *endpoints = reinterpret_cast<const peer::Endpoint *>(base + L::Endpoints);
    auto lane = peer::mixed_group(base, L::ArenaBytes, owner, 80, endpoints, device);
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + L::ReduceObservations) + 80 * pe;
    auto block = wse::init_block_group(args);
    auto compute = [&] {
        dsv41::index_qw::project_rotate_sum(
            reinterpret_cast<dsv41::F8 *>(base + L::Qr), reinterpret_cast<dsv41::E8 *>(base + L::QrScales),
            reinterpret_cast<__bf16 *>(base + L::X), reinterpret_cast<dsv41::F8 *>(base + L::QWeights),
            reinterpret_cast<dsv41::E8 *>(base + L::QScales), reinterpret_cast<__bf16 *>(base + L::WWeights),
            reinterpret_cast<float *>(base + L::Rotation), reinterpret_cast<float *>(base + L::Query),
            reinterpret_cast<float *>(base + L::Weight), lane, block, owner, pe,
            phase == 65 ? dsv41::index_qw::Phase::Project : dsv41::index_qw::Phase::Reduce
        );
    };
    if (phase == 65 && pe < 2) {
        auto barrier = wse::init_group(args, pe);
        lane.barrier = &barrier;
        compute();
    } else compute();
}

extern "C" void quantize_scan_query(int64_t *args) {
    auto *base = bytes(args[0]);
    const unsigned owner = args[2], device = args[4], query = args[5], pe = get_pe_id();
    auto lane = peer::mixed_group(
        base, L::ArenaBytes, owner, 120, reinterpret_cast<const peer::Endpoint *>(base + L::Endpoints), device
    );
    lane.observations = reinterpret_cast<peer::RouteObservation *>(base + L::ScanObservations) + 80 * pe;
    dsv41::index_qw::quantize_scan<__bf16>(
        reinterpret_cast<float *>(base + L::Query), reinterpret_cast<float *>(base + L::Weight), base + L::Codes,
        reinterpret_cast<__bf16 *>(base + L::ScaledWeights), query, pe, lane
    );
}

extern "C" void kernel_entry(int64_t *args) {
    if (args[3] == 65 || args[3] == 165) project_rotate_sum_index_qw(args);
    else quantize_scan_query(args);
}
