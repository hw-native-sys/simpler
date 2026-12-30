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
#include "index_projection.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/index_cache_tile.h"
#include <wse/collective.h>
#include "../../../../common/peer.h"
#include "../../../../common/peer_binding.h"
#include "../orchestration/layout.h"

namespace {
using c2::BF;
using c2::Channels;
using c2::ChunksPerRow;
using c2::ColsPerPe;
using c2::normalize_and_store;
using c2::Pes;
using c2::pool_pair;
using c2::PooledRows;
using c2::project_shard;
using c2::Rows;
using c2::Shard;
using c2::ShardK;
using namespace dsv41::c2_compressor;

uint8_t *data(const Tensor &tensor) {
    return reinterpret_cast<uint8_t *>(tensor.buffer.addr) +
           tensor.start_offset * (tensor.dtype == DataType::BFLOAT16 ? 2 : 1);
}

__attribute__((noinline)) void write_main_row(
    uint8_t *base, const Layout &layout, unsigned pe, uint64_t home, const uint16_t *values, const uint16_t *tail,
    unsigned batch
) {
    auto *record = reinterpret_cast<uint8_t *>(home + 320ull * layout.slots[batch]);
    auto *scales = reinterpret_cast<uint16_t *>(record + 256);
    constexpr unsigned GroupWidth = 16;
    const unsigned begin = pe * ColsPerPe / GroupWidth;
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + group;
        scales[index] = index_cache_tile::encode_main_group(values + group * GroupWidth, record + 8 * index);
    }
    if (pe == Pes - 1) {
        auto *rotated = reinterpret_cast<uint16_t *>(base + layout.rotated);
        const auto *rotation = reinterpret_cast<float *>(base + layout.rotation) + ShardK * batch;
        for (unsigned col = 0; col < ShardK; col += 32)
            index_cache_tile::rotate(tail + col, rotated + col, rotation + col);
        tail = rotated;
    }
    for (unsigned group = 0; group < ShardK / GroupWidth; ++group) {
        const unsigned index = begin + ShardK / GroupWidth + group;
        scales[index] = index_cache_tile::encode_main_group(tail + group * GroupWidth, record + 8 * index);
    }
}

void pool_and_normalize(
    uint8_t *base, const Layout &layout, unsigned pe, bool odd, unsigned batch, uint64_t home, uint8_t *prefix
) {
    const unsigned col = pe * ColsPerPe;
    const unsigned right_token = 2 * layout.pool + 1 - unsigned(odd);
    auto *right = reinterpret_cast<float *>(base + layout.exchange + ArDstOff) + right_token * Channels + col;
    const auto from_carry = odd && layout.pool == 0;
    auto *left = from_carry ? reinterpret_cast<float *>(base + (batch ? layout.next_carry : layout.carry)) + col :
                              right - Channels;
    auto *left_gate = left + (from_carry ? Channels : Rows * Channels);
    auto *right_gate = right + Rows * Channels;
    Shard<BF> first, second;
    pool_pair(left, left_gate, right, right_gate, first);
    pool_pair(left + ShardK, left_gate + ShardK, right + ShardK, right_gate + ShardK, second);
    auto output = [&](unsigned shard) {
        if (shard == layout.latent) return reinterpret_cast<BF *>(prefix + 128 * layout.pool);
        return reinterpret_cast<BF *>(base + layout.normalized + 128 * (shard - unsigned(shard > layout.latent)));
    };
    auto *a = output(2 * pe), *b = output(2 * pe + 1);
    normalize_and_store(first, second, reinterpret_cast<float *>(base + layout.gamma) + col, a, b);
    pipe_sync();
    peer::copy_bytes(base + layout.exchange + PoolPackOff + (2 * pe) * 128, a, 128);
    peer::copy_bytes(base + layout.exchange + PoolPackOff + (2 * pe + 1) * 128, b, 128);
    if (home) {
        pipe_sync();
        write_main_row(
            base, layout, pe, home, reinterpret_cast<const uint16_t *>(a), reinterpret_cast<const uint16_t *>(b), batch
        );
    }
}

void compress(int64_t *args) {
    auto *base = data(*reinterpret_cast<const Tensor *>(args[0]));
    struct StridedSend {
        uint32_t dst_core, src_off, dst_off, notify_off;
        uint32_t count, stride, bytes;
    };
    struct InputPhase {
        uint32_t device, local_core;
        uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
    };
    auto push_strided = [&](uint32_t device, uint32_t local_core, const StridedSend &s) {
        wse::AllToAllVSend entries[8];
        for (uint32_t j = 0; j < s.count; ++j)
            entries[j] = {1u, s.src_off + j * s.stride, s.dst_off + j * s.bytes, s.bytes, s.notify_off};
        wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, s.dst_core}}}};
        wse::alltoallv(args, pair, entries, s.count, {});
    };
    if (args[2] == 80) {
        if (!get_pe_id()) {
            const uint64_t dev_core = static_cast<uint64_t>(args[3]);
            const uint32_t device = static_cast<uint32_t>(dev_core);
            const uint32_t local_core = static_cast<uint32_t>(dev_core >> 32);
            const unsigned count = static_cast<unsigned>(args[4]);
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t w0 = static_cast<uint64_t>(args[5 + 3 * i]);
                const uint64_t w1 = static_cast<uint64_t>(args[6 + 3 * i]);
                const uint64_t w2 = static_cast<uint64_t>(args[7 + 3 * i]);
                StridedSend s{
                    static_cast<uint32_t>((w1 >> 32) & 0xffu), static_cast<uint32_t>(w0),
                    static_cast<uint32_t>(w0 >> 32),           static_cast<uint32_t>(w1),
                    static_cast<uint32_t>(w1 >> 40),           static_cast<uint32_t>(w2),
                    static_cast<uint32_t>(w2 >> 32),
                };
                push_strided(device, local_core, s);
            }
        }
        return;
    }
    const auto &layout = *reinterpret_cast<const Layout *>(base);
    auto *ws = base + layout.exchange;
    const auto &hdr = *reinterpret_cast<const CommHeader *>(ws + HeaderOff);
    const unsigned pe = get_pe_id(), batches = args[6];
    const bool odd = args[5] & 1;
    const unsigned rank = args[2];
    if (rank >= 80 || layout.state != (rank < 8 ? rank : Missing) || bool(layout.rotation) != bool(args[9]) ||
        (layout.pool != Missing && (layout.pool >= PooledRows || layout.latent >= 8)) ||
        (layout.latent != Missing) != bool(args[8] || ((layout.flags >> 16) & 0x7fff)))
        __builtin_trap();
    auto barrier = wse::init_group(args, args[4]);
    auto block = wse::init_block_group(args);
    auto *destination = base + (((layout.flags >> 16) & 0x7fff) * 64);
    auto *prefix = args[8] ? reinterpret_cast<uint8_t *>(args[8]) : destination;
    auto *k = reinterpret_cast<float *>(base + Partial), *g = k + Rows * Channels;
    for (unsigned batch = 0; batch < batches; ++batch) {
        if (batch && args[8]) {
            const auto &next = *reinterpret_cast<const peer::Endpoint *>(destination);
            if (next.device_id != hdr.device || next.core_id != hdr.local_core || next.extent != 512) __builtin_trap();
            prefix = reinterpret_cast<uint8_t *>(next.sram);
        }
        auto *x = batch ? reinterpret_cast<uint8_t *>(args[7]) : data(*reinterpret_cast<const Tensor *>(args[1]));
        if (!pe) {
            const auto *plan = ws + batch * InputBatchStride + InputPlanOff;
            const auto &in = *reinterpret_cast<const InputPhase *>(plan);
            const auto *sends = reinterpret_cast<const StridedSend *>(plan + sizeof(InputPhase));
            for (unsigned i = 0; i < in.send_count; ++i)
                push_strided(in.device, in.local_core, sends[i]);
            if (in.has_recv) {
                wse::CollectiveGroup<2> pair{1u, {{{in.device, in.recv_src_core}, {in.device, in.local_core}}}};
                wse::alltoallv(args, pair, nullptr, 0u, {in.recv_notify_off, in.recv_bytes});
            }
        }
        pipe_sync();
        block.sync();
        if (layout.flags & (1u << batch)) x = base + ((layout.flags >> 2 & 16383) * 64) + 1024 * batch;
        project_shard(
            reinterpret_cast<BF *>(x), reinterpret_cast<BF *>(base + Wk) + 128 * pe,
            reinterpret_cast<BF *>(base + Wg) + 128 * pe, k + 128 * pe, g + 128 * pe
        );
        pipe_sync();
        barrier.sync();
        if (!pe) {
            const auto &ar = *reinterpret_cast<const Table<80> *>(ws + ReduceTblOff);
            wse::allreduce<float>(args, ar.group, ar.buffers, ReducePayload, wse::ReduceOp::SUM);
        }
        pipe_sync();
        barrier.sync();
        const bool final = batch + 1 == batches;
        if (layout.pool != Missing) {
            pipe_sync();
            pool_and_normalize(base, layout, pe, odd, batch, args[9], prefix);
            if (!final && odd && layout.pool == 0) {
                const uint8_t *ar_dst = ws + ArDstOff;
                peer::copy_bytes(base + layout.next_carry + pe * 512, ar_dst + 7 * 2048 + pe * 512, 512);
                peer::copy_bytes(base + layout.next_carry + 2048 + pe * 512, ar_dst + 16384 + 7 * 2048 + pe * 512, 512);
            }
            pipe_sync();
            block.sync();
        }
        if (final && layout.state != Missing && !pe) {
            const unsigned first = 4 * (6 + odd) + 2 * (layout.state % 2);
            const bool gate = layout.reducer == first + 32 || layout.reducer == first + 33;
            auto *dest = base + Partial + 2048 * (6 + odd) + 256 * layout.state + (gate ? 16384 - 256 : 0);
            const unsigned src_col = (layout.state / 2) * 512 + (layout.state % 2) * 256;
            const uint8_t *ar_dst = ws + ArDstOff;
            peer::copy_bytes(dest, ar_dst + (6 + odd) * 2048 + src_col, 256);
            peer::copy_bytes(dest + 256, ar_dst + 16384 + (6 + odd) * 2048 + src_col, 256);
        }
        pipe_sync();
        barrier.sync();
        if (hdr.run_phase4_mask & (1u << batch)) {
            if (!pe && layout.pool != Missing) {
                const auto &g4 = *reinterpret_cast<const Table<4> *>(ws + GatherTblOff);
                wse::gather(args, g4.group, g4.buffers, 1024u);
            }
            pipe_sync();
            barrier.sync();
            if (!pe && hdr.is_pool0) {
                for (unsigned s = 0; s < 8; ++s) {
                    const unsigned pos = hdr.scatter_pos[s];
                    for (unsigned p = 0; p < 4; ++p)
                        peer::copy_bytes(
                            ws + ScatterSrcOff + (pos * 4 + p) * 128, ws + GatherDstOff + (p * 8 + s) * 128, 128
                        );
                }
                pipe_sync();
            }
            if (!pe && hdr.scatter_n) {
                if (hdr.scatter_n == 8u) {
                    const auto &sc = *reinterpret_cast<const Table<8> *>(ws + ScatterTblOff);
                    wse::scatter(args, sc.group, sc.buffers, 512u);
                } else {
                    const auto &sc = *reinterpret_cast<const Table<9> *>(ws + ScatterTblOff);
                    wse::scatter(args, sc.group, sc.buffers, 512u);
                }
            }
            pipe_sync();
            barrier.sync();
            if (!pe && hdr.has_latent) peer::copy_bytes(prefix, ws + ScatterDstOff, 512u);
            pipe_sync();
            barrier.sync();
        }
        // All 80 Cores retire the first distributed K prefix before any normalization storage is reused.
        if (!final && (layout.flags & 0x80000000u)) {
            pipe_sync();
            barrier.sync();
        }
    }
    pipe_sync();
    barrier.sync();
}
}  // namespace
extern "C" void c2_compress(int64_t *args) {
    operator_linx::invoke(args, [&] {
        compress(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { c2_compress(args); }
