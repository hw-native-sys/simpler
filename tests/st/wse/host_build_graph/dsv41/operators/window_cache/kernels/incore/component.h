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
#pragma once
#include "cache_math.h"
namespace window_cache {
inline void prepare_cache_shard(int64_t *runtime, const Tensor &local, const Tensor &source, unsigned owner) {
    wse::SramView private_view, input_view;
    if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes ||
        !wse::make_sram_view(runtime, local, private_view, get_core_id()))
        throw std::runtime_error("window_cache arena must belong to executing Core application SRAM");
    if (owner < 80 || owner >= 112)
        return;
    if (source.dtype != DataType::FLOAT32 || !source.is_contiguous || source.numel() < 8 * 512 ||
        !wse::make_sram_view(runtime, source, input_view, get_core_id()))
        throw std::runtime_error("window_cache source must belong to executing Core application SRAM");
    auto *private_bytes = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    auto *input_bytes = reinterpret_cast<float *>(source.buffer.addr) + source.start_offset;
    if (owner < 80 || owner >= 112)
        return;
    auto *arena = private_bytes;
    const unsigned pe = get_pe_id(), rank = owner - 80, row = rank / 4;
    auto block = wse::init_block_group(runtime);
    const auto *raw = reinterpret_cast<float *>(input_bytes) + 512 * row;
    const unsigned offset = 32 * pe, channel = 128 * (rank % 4) + offset;
    const float inverse = rms_inverse(raw, at<float>(arena, Scratch), block, pe);
    auto *gamma = at<uint16_t>(arena, Gamma);
    uint16_t normalized[32];
    for (unsigned i = 0; i < 32; ++i) {
        const float rounded = from_bf16(bf16(raw[channel + i]));
        const float unit = rounded * inverse;
        const float scaled = unit * from_bf16(gamma[offset + i]);
        normalized[i] = bf16(scaled);
    }
    if (channel >= 448)
        rotate_chunk(normalized, at<float>(arena, Rotation) + 64 * row + channel - 448);
    quant_group(normalized, arena + Shard + offset, at<uint16_t>(arena, Shard + 128) + pe);
}
}  // namespace window_cache
