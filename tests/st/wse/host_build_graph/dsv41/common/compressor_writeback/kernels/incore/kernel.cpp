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
#include <array>
#include <wse/collective.h>
#include <wse/pipe_sync.h>
#include "intrinsic.h"
#include "tensor.h"
#include "../../../linx_core_context.h"
#include "../../../../operators/k/kernels/incore/write_records.h"

namespace {
constexpr uint32_t HeaderOff = 128u;
constexpr uint32_t PackMetaOff = 192u;
constexpr uint32_t ProbePermOff = 256u;
constexpr uint32_t PubTblOff = 320u;
constexpr uint32_t GatherTblOff = 704u;
constexpr uint32_t ProbeSrcOff = 1664u;
constexpr uint32_t ProbeDstOff = 1856u;
constexpr uint32_t ProbeBytes = 136u;

struct WritebackHeader {
    uint32_t pub_count;
    uint32_t pub_bytes;
    uint32_t gather_count;
    uint32_t is_probe;
    uint32_t is_packer;
    uint32_t probe_out_off;
    uint32_t reserved[10];
};

struct PackSlice {
    uint32_t src_off;
    uint32_t bytes;
};

template <size_t N>
void run_bcast(int64_t *args, const uint8_t *tbl, uint32_t bytes) {
    const auto &grp = *reinterpret_cast<const wse::CollectiveGroup<N> *>(tbl);
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    const auto &bufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, N> *>(tbl + BufOff);
    wse::broadcast(args, grp, bufs, bytes);
}

template <size_t N>
void run_gather(int64_t *args, const uint8_t *tbl, uint32_t bytes) {
    const auto &grp = *reinterpret_cast<const wse::CollectiveGroup<N> *>(tbl);
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    const auto &bufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, N> *>(tbl + BufOff);
    wse::gather(args, grp, bufs, bytes);
}

void write_replicas(int64_t *args, unsigned pe) {
    const unsigned rows = args[1];
    auto *source = reinterpret_cast<const uint8_t *>(args[5]);
    if (!source) return;
    const uint32_t split[] = {uint32_t(args[3]), uint32_t(uint64_t(args[3]) >> 32)};
    const uint32_t packed[] = {uint32_t(args[4]), uint32_t(uint64_t(args[4]) >> 32)};
    dsv41::k::write_records(
        source, reinterpret_cast<uint8_t *>(args[6]), reinterpret_cast<uint8_t *>(args[7]),
        reinterpret_cast<uint8_t *>(args[8]), args[2], split, packed, rows, pe
    );
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto group = wse::init_group(args, 4);
        const auto pe = get_pe_id();
        pipe_sync();
        group.sync();
        const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
        auto *ws = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
        const auto &hdr = *reinterpret_cast<const WritebackHeader *>(ws + HeaderOff);
        const uint64_t local_base = reinterpret_cast<uint64_t>(ws) - hdr.reserved[0];
        if (args[1]) {
            if (!pe && hdr.pub_count) {
                if (hdr.pub_count == 8u) run_bcast<8>(args, ws + PubTblOff, hdr.pub_bytes);
                else if (hdr.pub_count == 9u) run_bcast<9>(args, ws + PubTblOff, hdr.pub_bytes);
                else __builtin_trap();
            }
            pipe_sync();
            wse::init_block_group(args).sync();
            write_replicas(args, pe);
            pipe_sync();
            group.sync();
        }
        if (!pe && hdr.gather_count) {
            if (hdr.is_packer) {
                const auto *meta = reinterpret_cast<const PackSlice *>(ws + PackMetaOff);
                uint64_t dst = reinterpret_cast<uint64_t>(ws + ProbeSrcOff);
                for (unsigned i = 0; i < 4u; ++i) {
                    wse::detail::tile_copy(dst, local_base + meta[i].src_off, meta[i].bytes);
                    dst += meta[i].bytes;
                }
            }
            if (hdr.gather_count == 8u) run_gather<8>(args, ws + GatherTblOff, ProbeBytes);
            else if (hdr.gather_count == 9u) run_gather<9>(args, ws + GatherTblOff, ProbeBytes);
            else __builtin_trap();
            if (hdr.is_probe) {
                const uint8_t *perm = ws + ProbePermOff;
                const uint64_t dst_base = local_base + hdr.probe_out_off;
                for (unsigned slot = 0; slot < 16u; ++slot) {
                    wse::detail::tile_copy(
                        dst_base + slot * 68u, reinterpret_cast<uint64_t>(ws + ProbeDstOff + perm[slot] * 68u), 68u
                    );
                }
            }
        }
        pipe_sync();
        group.sync();
    });
}
