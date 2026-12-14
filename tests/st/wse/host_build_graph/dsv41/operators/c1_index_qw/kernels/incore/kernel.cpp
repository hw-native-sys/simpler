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
#include "../orchestration/layout.h"
#include "sram_args.h"
#include "../../../../common/index_qw.h"
namespace {
using namespace dsv41::index_qw;
namespace L = index_qw_layout;
template <class T>
T *at(uint8_t *base, uint64_t offset) {
    return reinterpret_cast<T *>(base + offset);
}
peer::Group bind(uint8_t *base, unsigned rank, unsigned device, unsigned pe, uint64_t observation, unsigned members) {
    auto group = peer::mixed_group(base, L::ArenaBytes, rank, members, at<peer::Endpoint>(base, L::Endpoints), device);
    group.observations = at<peer::RouteObservation>(base, observation) + 80 * pe;
    return group;
}
}  // namespace
extern "C" void project_rotate_sum_index_qw(
    uint8_t *base, unsigned rank, unsigned pe, unsigned device, unsigned phase, const int64_t *args
) {
    auto group = bind(base, rank, device, pe, L::ReduceObservations, 80);
    auto block = wse::init_block_group(args);
    const auto invoke = [&](const wse::Group *barrier) {
        group.barrier = barrier;
        dsv41::index_qw::project_rotate_sum(
            at<dsv41::F8>(base, L::Qr), at<dsv41::E8>(base, L::QrScales), at<Bf16>(base, L::X),
            at<dsv41::F8>(base, L::QWeights), at<dsv41::E8>(base, L::QScales), at<Bf16>(base, L::WWeights),
            at<float>(base, L::Rotation), at<float>(base, L::Query), at<float>(base, L::Weight), group, block, rank, pe,
            phase == 65 ? Phase::Project : Phase::Reduce
        );
    };
    if (phase == 65 && pe < 2) {
        const auto lane = wse::init_group(args, pe);
        invoke(&lane);
    } else invoke(nullptr);
}

extern "C" void quantize_scan_query(uint8_t *base, unsigned rank, unsigned pe, unsigned device, unsigned query) {
    auto group = bind(base, rank, device, pe, L::ScanObservations, 120);
    dsv41::index_qw::quantize_scan<float>(
        at<float>(base, L::Query), at<float>(base, L::Weight), at<uint8_t>(base, L::Codes),
        at<float>(base, L::ScaledWeights), query, pe, group
    );
}
extern "C" void normalize_c1_latent(uint8_t *base, unsigned rank, unsigned device, bool consume) {
    auto group = peer::mixed_group(base, L::ArenaBytes, rank, 8, at<peer::Endpoint>(base, L::Endpoints), device);
    group.writes = at<peer::WriteObservation>(base, L::LatentObservations);
    group.write_completions =
        at<peer::WriteObservation>(base, L::LatentObservations + 8 * sizeof(peer::WriteObservation));
    dsv41::index_qw::normalize_latent(
        at<float>(base, L::LatentInput), at<float>(base, L::Gamma), at<Bf16>(base, L::LatentOutput),
        at<Bf16>(base, L::LatentShards), rank, group, consume
    );
}
extern "C" void kernel_entry(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &publication = *reinterpret_cast<const Tensor *>(args[1]);
    wse::SramView view;
    if (!wse::make_sram_view(args, arena, view, get_core_id(args)) || arena.shapes[0] != L::ArenaBytes)
        __builtin_trap();
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr) + arena.start_offset;
    const unsigned rank = args[2], phase = args[3], device = args[4], query = args[5], pe = get_pe_id(args);
    const auto &own = at<peer::Endpoint>(base, L::Endpoints)[rank];
    if (own.sram != reinterpret_cast<uint64_t>(base) || own.device_id != device ||
        own.core_id != static_cast<unsigned>(get_core_id(args)) ||
        own.published != publication.buffer.addr + publication.start_offset)
        __builtin_trap();
    if (phase == 65 || phase == 165) project_rotate_sum_index_qw(base, rank, pe, device, phase, args);
    else if (phase == 68) {
        quantize_scan_query(base, rank, pe, device, query);
    } else if (phase == 69 || phase == 169) normalize_c1_latent(base, rank, device, phase == 169);
    else __builtin_trap();
}
