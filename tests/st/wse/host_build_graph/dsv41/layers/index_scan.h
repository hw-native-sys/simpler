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

#include "../operators/indexer_qw/kernels/orchestration/orchestration.h"

#include "../operators/retrieval/kernels/orchestration/orchestration.h"

namespace dsv41::layers {
// The layer reserves the K138 inputs before giving the remaining aligned range to Indexer.
template <class Row>
void bind_index_scan(indexer_qw::IndexInputs &index, const Row &row) {
    indexer_qw::bind_graph(index, row);
    for (unsigned o = 0; o < 120; ++o) {
        const bool receiver = index.token[o] < 8;
        if (!receiver && o % 30 >= 20) continue;
        const auto space = row.workspace("index", indexer_qw::core(o));
        const bool remote_weight = receiver && !Row::observe_index_weights && o != index.w_owner;
        const unsigned record = receiver ? 2176 : 0;
        const unsigned start = record + (remote_weight ? 128 : 0);
        if (space.nbytes() <= start) throw std::invalid_argument("short Indexer to Scan workspace");
        if (receiver) index.scan_q[o] = space.slice(0, 0, record);
        if (remote_weight) index.scan_w[o] = space.slice(0, record, record + 64);
        indexer_qw::bind_workspace(
            index, o, space.slice(0, start, space.nbytes()), Row::observe_index_weights, Row::raw_index_angles
        );
    }
    indexer_qw::finish_fields(index);
}

// MultiLayer grants each producer one generation before binding the layer.
struct ScanTargets {
    std::array<retrieval::Tensor, 120> workspace, candidate;
    std::array<retrieval::Tensor, 8> roots;
    std::array<retrieval::Tensor, 80> headers;
};

template <class Row>
ScanTargets plan_scan_targets(const Row &row) {
    ScanTargets targets{};
    const bool c1 = row.variant.c1(), rescan = row.variant.rescan();
    for (unsigned o = 0; o < 120; ++o) {
        const auto core = 36 * (o / 30) + o % 30;
        const unsigned t = 2 * (o / 30) + (o % 6) / 3, s = 5 * (o % 3) + (o % 30) / 6;
        const auto storage = row.workspace("scan", core);
        const auto size =
            c1 ? retrieval::c1::workspace_bytes(o, row.start, rescan) : retrieval::workspace_bytes(o, row.start);
        if (storage.dtype != DataType::UINT8 || !storage.is_contiguous || size > storage.nbytes())
            throw std::invalid_argument("short Scan workspace");
        targets.workspace[o] = storage.slice(0, 0, size);
        auto cursor = (size + 127) & ~127u;
        auto header = [&](const char *name, unsigned bytes) {
            auto reserve = [&]() {
                if (cursor + bytes > storage.nbytes()) throw std::invalid_argument("short Scan header grant");
                const auto start = cursor;
                cursor += (bytes + 127) & ~127u;
                return storage.slice(0, start, start + bytes);
            };
            auto target = row.has(name, core) ? row(name, core) : reserve();
            if (target.dtype != DataType::UINT8 || !target.is_contiguous || target.nbytes() != bytes)
                throw std::invalid_argument("invalid Scan target");
            // Scan only publishes a live prefix. Keep the unused IDs at -1.
            std::memset(reinterpret_cast<void *>(target.buffer.addr + target.start_offset), 0xff, bytes);
            return target;
        };
        if (c1 && !rescan) targets.candidate[o] = header("C1.candidate", 8196);
        if (!c1 && !s) targets.roots[t] = header("C2.root", 2052);
        if (s < 10) targets.headers[10 * t + s] = header(c1 ? "C1.fa" : "C2.fa", 2052);
    }
    return targets;
}
}  // namespace dsv41::layers
