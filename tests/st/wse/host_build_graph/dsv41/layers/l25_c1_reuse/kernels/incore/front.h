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
#include "../../../../operators/hc_qa/kernels/incore/arithmetic.h"
#include "../../../../operators/qa_norm/kernels/incore/qa_norm.h"
#include "../../../../operators/window_qkv/kernels/incore/component.h"
#include "../../../../operators/window_cache/kernels/incore/component.h"
#include "layout.h"
namespace layer25 {
inline Tensor view(const Tensor &parent, uint64_t offset, uint64_t extent) {
    if (parent.dtype != DataType::UINT8 || !parent.is_contiguous || parent.numel() < offset + extent)
        throw std::invalid_argument("layer private byte view exceeds its ordinary Tensor");
    return parent.slice(0, offset, offset + extent);
}
inline uint8_t *address(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) + tensor.start_offset;
}
inline const Tensor &argument(int64_t *args, unsigned index) { return *reinterpret_cast<const Tensor *>(args[index]); }
inline void front_hcqa(int64_t *args, unsigned part) {
    const Tensor &local = argument(args, 0), &gm = argument(args, 1), &exchange = argument(args, 2);
    const unsigned rank = args[3], pe = get_pe_id();
    auto own = view(local, HC, hcqa::ArenaBytes);
    hcqa::Context compute(args, own, gm, rank);
    if (part <= 2) {
        if (rank < 80) {
            if (part == 0) {
                hcqa::prepare_local(compute);
                compute.block().sync();
            }
            hcqa::reduce_stats(compute, part);
            if (part == 2) {
                compute.block().sync();
                hcqa::finish_sharded(compute);
            }
        }
        if (part < 2) return;
    }
    if (part == 2 || part == 3) {
        auto group = wse::init_group(args, 4 + pe);
        const unsigned ordered_rank = rank < 80 ? 10 + rank / 4 : (rank - 80) / 4;
        if (group.rank() != ordered_rank || group.size() != 30)
            throw std::runtime_error("layer Device-local hidden gather membership mismatch");
        auto *mail = address(exchange);
        if (part == 2 && rank < 80)
            std::memcpy(mail + rank * 1024 + pe * 256, compute.arena + hcqa::Norm + pe * 256, 256);
        if (part == 3 && rank >= 80) {
            auto *destination = address(local) + Projection + window_qkv::Norm;
            for (unsigned source = 0; source < 80; ++source) {
                auto request = wse::dma_submit(
                    args, {reinterpret_cast<uint64_t>(destination + source * 1024 + pe * 256),
                           reinterpret_cast<uint64_t>(mail + source * 1024 + pe * 256), 1, 256, 0, 0});
                wse::dma_wait(args, request);
                wse::dma_release(args, request);
            }
        }
        pipe_sync();
        group.sync();
        if (part == 2) return;
    }
    if (rank < 80) {
        if (part == 3) {
            compute.block().sync();
            hcqa::project_qa_columns(compute);
            compute.block().sync();
        }
        hcqa::reduce_qa(compute, part - 3);
        if (part == 5) hcqa::finalize(compute);
    }
}

inline void front_query(int64_t *args, unsigned part) {
    const Tensor &local = argument(args, 0), &gm = argument(args, 1);
    const unsigned rank = args[2];
    if (rank >= 80) return;
    std::array<Tensor, 11> fields = {
        view(local, HC + hcqa::Qa, 20480),
        view(local, Packet + qa_norm::Gamma, 256),
        view(local, HC + hcqa::X, 4096),
        view(local, HC + hcqa::Norm, 1024),
        view(local, HC + hcqa::Q, 512),
        view(local, HC + hcqa::Qscale, 16),
        view(local, HC + hcqa::Coefficients, 768),
        view(local, Packet + qa_norm::Scratch, 528),
        view(local, Projection + window_qkv::Packet, qa_norm::PacketBytes),
        view(local, Projection + window_qkv::Prefix, 324),
        view(local, Packet + qa_norm::Observe, 128)};
    qa_norm::Context::Bindings bindings{};
    for (unsigned i = 0; i < 11; ++i)
        bindings[i] = &fields[i];
    bindings[11] = &gm;
    qa_norm::Context packet(args, rank, bindings);
    qa_norm::prepare_window_packet(packet, part);
    if (part == 1 && rank < 64) {
        auto projection = view(local, Projection, window_qkv::ArenaBytes);
        window_qkv::Context compute(args, projection, rank);
        window_qkv::project_query(compute);
    }
}
inline void front_key_value(int64_t *args, unsigned part) {
    const Tensor &local = argument(args, 0), &gm = argument(args, 1);
    const unsigned rank = args[2];
    if (rank < 80 || rank >= 120) return;
    auto projection = view(local, Projection, window_qkv::ArenaBytes);
    window_qkv::Context compute(args, projection, rank - 80, &gm);
    window_qkv::project_kv(compute, part);
    if (part == 2 && rank < 112) {
        auto cache = view(local, Cache, window_cache::ArenaBytes);
        const uint32_t shape[] = {8, 512};
        auto partial =
            simpler::hbg::make_tensor_external(compute.arena + window_qkv::Partial, shape, 2, DataType::FLOAT32);
        window_cache::prepare_cache_shard(args, cache, partial, rank);
    }
}
}  // namespace layer25
