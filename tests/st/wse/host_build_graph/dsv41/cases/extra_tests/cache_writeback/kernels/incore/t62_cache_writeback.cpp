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
#include "../../../../../operators/indexer_k/kernels/incore/kernel.h"
#include "../orchestration/layout.h"

namespace {
using namespace dsv41::compressor_writeback;
template <size_t N>
void run_bcast(int64_t *args, const uint8_t *tbl, uint32_t bytes) {
    const auto &grp = *reinterpret_cast<const wse::CollectiveGroup<N> *>(tbl);
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    const auto &bufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, N> *>(tbl + BufOff);
    wse::broadcast(args, grp, bufs, bytes);
}

uint8_t *field(int64_t arg) {
    const auto &v = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint8_t *>(v.buffer.addr) + v.start_offset;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto group = wse::init_group(args, 4);
        const auto pe = get_pe_id();
        pipe_sync();
        group.sync();
        const unsigned rows = args[Fields], parts = args[Fields + 1];
        WritebackHeader hdr{};
        for (unsigned i = 0; i < parts; ++i) {
            const unsigned begin = i * sizeof(hdr) / parts, end = (i + 1) * sizeof(hdr) / parts;
            __builtin_memcpy(reinterpret_cast<uint8_t *>(&hdr) + begin, field(args[i]), end - begin);
        }
        if (!pe && hdr.pub_count) {
            const auto *table = field(args[parts]);
            if (hdr.pub_count == 8) run_bcast<8>(args, table, rows * 68);
            else if (hdr.pub_count == 9) run_bcast<9>(args, table, rows * 68);
            else __builtin_trap();
        }
        pipe_sync();
        wse::init_block_group(args).sync();
        if (hdr.is_writer) {
            // The last input before the eight output views holds the local records.
            dsv41::indexer_k::write_records(field(args[Fields - 9]), args + Fields - 8, rows, pe);
        }
        pipe_sync();
        group.sync();
    });
}
