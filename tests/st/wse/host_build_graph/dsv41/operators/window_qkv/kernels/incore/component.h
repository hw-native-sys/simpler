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
#include "quantize.h"
namespace window_qkv {
// Ordinary Tensor bindings retain the enclosing entry's native runtime context.
struct Context {
    int64_t *runtime;
    uint8_t *arena;
    float *shared;
    unsigned rank, pe, group_base;
    Context(
        int64_t *args, const Tensor &local, unsigned logical_rank, const Tensor *gm = nullptr,
        unsigned first_group = 0) :
        runtime(args),
        shared(nullptr), rank(logical_rank), pe(get_pe_id()), group_base(first_group) {
        wse::SramView view;
        if (local.dtype != DataType::UINT8 || !local.is_contiguous || local.numel() < ArenaBytes ||
            !wse::make_sram_view(args, local, view, get_core_id()))
            throw std::invalid_argument("window_qkv arena must belong to executing Core application SRAM");
        arena = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
        if (gm) {
            if (gm->dtype != DataType::FLOAT32 || !gm->is_contiguous || gm->numel() * sizeof(float) < SharedBytes)
                throw std::invalid_argument("window_qkv shared home GM view is incomplete");
            shared = reinterpret_cast<float *>(gm->buffer.addr) + gm->start_offset;
        }
    }
};
inline void project_query(Context &c) {
    auto *arena = c.arena;
    const unsigned pe = c.pe;
    auto *prefix = at<uint32_t>(arena, Prefix);
    auto *packet = arena + Packet;
    for (unsigned token = 2 * pe; token < 2 * (pe + 1); ++token)
        for (unsigned lane = 0; lane < 10; ++lane) {
            const auto *qr = packet + prefix[10 * token + lane] + 5648;
            std::memcpy(arena + Qr + 1280 * token + 128 * lane, qr + 256, 128);
            std::memcpy(arena + Qs + 40 * token + 4 * lane, qr + 384, 4);
        }
    pipe_sync();
    wse::init_block_group(c.runtime).sync();
    project<1280>(arena, Qr, Qs, Wq, Sq, Qraw);
    auto *raw = at<float>(arena, Qraw);
    auto *out = at<uint16_t>(arena, Query);
    auto *rotation = at<float>(arena, Rotation);
    for (unsigned token = 0; token < 8; ++token)
        for (unsigned n = 128 * pe; n < 128 * (pe + 1); n += 2) {
            const float a = from_bf16(bf16(raw[token * 512 + n]));
            const float b = from_bf16(bf16(raw[token * 512 + n + 1]));
            if (n >= 448) {
                const auto index = token * 64 + n - 448;
                const float cosine = rotation[index], sine = rotation[index + 1];
                const float even_direct = a * cosine, even_cross = b * sine;
                const float odd_direct = b * cosine, odd_cross = a * sine;
                out[token * 512 + n] = bf16(even_direct - even_cross);
                out[token * 512 + n + 1] = bf16(odd_direct + odd_cross);
            } else {
                out[token * 512 + n] = bf16(a);
                out[token * 512 + n + 1] = bf16(b);
            }
        }
}
inline void project_kv(Context &c, unsigned phase) {
    if (!c.shared) throw std::invalid_argument("window KV requires its ordinary GM Tensor");
    auto *arena = c.arena;
    auto *shared = c.shared;
    const unsigned pe = c.pe, rank = c.rank;
    auto block = wse::init_block_group(c.runtime);
    auto lane = wse::init_group(c.runtime, c.group_base + pe);
    if (lane.rank() != rank / 4 || lane.size() != 10) throw std::runtime_error("window KV lane rank mismatch");
    auto *partial = at<float>(arena, Partial) + pe * 1024;
    auto *publish = shared + rank * 4096 + pe * 1024;
    if (phase == 0) {
        auto *norm = at<uint16_t>(arena, Norm);
        auto *codes = at<F8>(arena, X);
        auto *scales = at<uint8_t>(arena, Xs);
        for (unsigned token = 2 * pe; token < 2 * (pe + 1); ++token)
            for (unsigned group = 0; group < 4; ++group) {
                const unsigned shard = 2 * rank + group / 2;
                const unsigned start = (shard * 8 + token) * 64 + (group % 2) * 32;
                scales[token * 4 + group] = quantize_group(codes + token * 128 + group * 32, norm + start);
            }
        pipe_sync();
        block.sync();
        project<128>(arena, X, Xs, Wkv, Skv, Partial);
        block.sync();
        for (unsigned chunk = 0; chunk < 32; ++chunk)
            copy_chunk(publish + chunk * 32, partial + chunk * 32);
        pipe_sync();
        lane.sync();
        return;
    }
    if (phase == 1) {
        if (rank < 32) {
            auto *staging = at<float>(arena, Staging) + pe * 40 * 32;
            auto request = wse::dma_submit(
                c.runtime, {reinterpret_cast<uint64_t>(staging),
                            reinterpret_cast<uint64_t>(shared + pe * 1024 + rank * 32), 40, 128, 16384, 128});
            wse::dma_wait(c.runtime, request);
            Chunk sum, input;
            Global<float, 1, 32> first(staging);
            pto::TLOAD(sum, first);
            for (unsigned source = 1; source < 40; ++source) {
                Global<float, 1, 32> from(staging + source * 32);
                pto::TLOAD(input, from);
                pto::TADD(sum, sum, input);
            }
            Global<float, 1, 32> owner(partial + rank * 32), published(publish + rank * 32);
            pto::TSTORE(owner, sum);
            pto::TSTORE(published, sum);
            pipe_sync();
            wse::dma_release(c.runtime, request);
        }
        lane.sync();
        return;
    }
    for (unsigned chunk = 0; chunk < 32; ++chunk) {
        if (chunk == rank) continue;
        auto request = wse::dma_submit(
            c.runtime, {reinterpret_cast<uint64_t>(partial + chunk * 32),
                        reinterpret_cast<uint64_t>(shared + chunk * 4096 + pe * 1024 + chunk * 32), 1, 128, 0, 0});
        wse::dma_wait(c.runtime, request);
        wse::dma_release(c.runtime, request);
    }
    pipe_sync();
    lane.sync();
    block.sync();
}
}  // namespace window_qkv
