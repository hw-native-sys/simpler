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
#include "intrinsic.h"
#include "tensor.h"
#include "../../../exchange/indexed_rows.h"
#include "../../../linx_core_context.h"
#include "../../../../operators/k/kernels/incore/write_records.h"

namespace {
void write_replicas(int64_t *args, unsigned pe) {
    const unsigned rows = args[1];
    auto *source = reinterpret_cast<const uint8_t *>(args[5]);
    if (!source) return;
    if (args[11]) source = exchange::range(*reinterpret_cast<const peer::Endpoint *>(source), 0, rows * 68);
    const uint32_t split[] = {uint32_t(args[3]), uint32_t(uint64_t(args[3]) >> 32)};
    const uint32_t packed[] = {uint32_t(args[4]), uint32_t(uint64_t(args[4]) >> 32)};
    dsv41::k::write_records(
        source, reinterpret_cast<uint8_t *>(args[6]), reinterpret_cast<uint8_t *>(args[7]),
        reinterpret_cast<uint8_t *>(args[8]), args[2], split, packed, rows, args[0], get_core_id(args), pe
    );
}

void read_latest(const peer::Endpoint *table, uint8_t *destination, unsigned pe) {
    // The split and combined copies are independent observations at the same logical position.
    for (unsigned replica = pe; replica < 8; replica += 4) {
        for (unsigned i = 0; i < 4; ++i) {
            const auto &src = table[4 * replica + i];
            const unsigned size = (i & 1) ? 4 : 64;
            if (src.extent != size) __builtin_trap();
            auto *out = destination + 136 * replica + (i / 2) * 68 + (i % 2) * 64;
            exchange::read_indexed_row(src, 0, size, 1, out);
        }
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto group = wse::init_group(args, 4);
        const auto pe = get_pe_id();
        pipe_sync();
        group.sync();
        if (args[1]) {
            write_replicas(args, pe);
            pipe_sync();
            group.sync();
        }
        if (args[9])
            read_latest(reinterpret_cast<const peer::Endpoint *>(args[9]), reinterpret_cast<uint8_t *>(args[10]), pe);
        pipe_sync();
        group.sync();
    });
}
