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
#include <cstdint>
#include "layout.h"
#include "../../../mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../indexer_q/kernels/orchestration/orchestration.h"
#include "../../../indexer_head_weights/kernels/orchestration/orchestration.h"
namespace dsv41::indexer_qw {
using Groups = indexer_head_weights::Groups;

// ── Business Orchestration ────────────

inline void orchestrate_with_query(const Groups &graph, mla_prolog::MlaInputs &front, IndexInputs &index) {
    index.norm = front.norm;
    indexer_head_weights::project(graph, index);

    mla_prolog::orchestrate_projection(graph, front);
    mla_prolog::orchestrate_qa(graph, front);
    mla_prolog::orchestrate_qr(graph, front);
    mla_prolog::orchestrate_q(graph, front);
    indexer_q::project(index);
    mla_prolog::gather_query(graph, front);
    indexer_q::post(index);
}

inline void decode_host(IndexInputs &f, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned home);

inline void
orchestrate_host(const Groups &graph, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, IndexInputs &f) {
    if (scalar >= root.scalar_count() || root.scalar<unsigned>(scalar++))
        throw std::invalid_argument("unexpected W transfer");
    auto w = indexer_head_weights::decode(root, tensor, scalar);
    if (!w.projection || w.home != 37 || w.kernel != 131) throw std::invalid_argument("invalid independent W");
    f.result = w.result;
    decode_host(f, root, tensor, scalar, w.cores[w.home]);
    indexer_head_weights::reduce(graph, w);
    indexer_q::project(f);
    indexer_q::post(f);
}

// ── Field Decoding ────────────────────

// Receiver order is token then stripe. Each column is bound in ascending physical core order.
inline void configure(IndexInputs &f, bool c1, unsigned start, bool rescan, bool pinned = false) {
    f.c1 = c1;
    f.rank.fill(64);
    if (start > 131064 || (!c1 && (rescan || (start != 1 && start != 1023 && start != 131064))))
        throw std::invalid_argument("invalid Indexer batch");
    for (unsigned r = 0; r < 64; ++r) {
        const unsigned k = f.query_cores[r];
        const unsigned j = r / 4;
        const auto column = k % 30;
        if (k / 30 != r % 4 || column >= 20 || (j == 15 && k <= f.query_cores[r - 32]) || f.rank[owner(k)] != 64 ||
            (j % 8 == 7 ? column % 3 != 2 : column != 3 * (j % 8) + j / 8))
            throw std::invalid_argument("invalid QR placement");
        f.rank[owner(k)] = r;
        f.query_owner[r] = owner(k);
    }
    f.token.fill(8);
    f.count = 0;
    for (unsigned t = 0; t < 8; ++t) {
        const unsigned blocks = (start + t + 8) / 8;
        for (unsigned s = 0; s < 15; ++s) {
            if (c1) {
                if (blocks * (s + 1) / 15 == blocks * s / 15 && !(rescan && blocks >= 2 && s == 14)) continue;
            } else if (start == 1 && s != 14) continue;
            constexpr unsigned cross[3][15] = {
                {14, 1, 2, 0, 4, 11, 7, 5, 8, 9, 3, 10, 12, 13, 6},
                {3, 1, 2, 0, 4, 11, 6, 5, 8, 9, 7, 10, 12, 13, 14},
                {5, 1, 2, 3, 4, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14}
            };
            unsigned slot = (!c1 && start == 1023) ? cross[std::min(t, 2u)][s] : s;
            unsigned o = c1 || pinned || start == 1023 ? 30 * (t / 2) + 3 * (t % 2) + slot / 5 + 6 * (slot % 5) :
                                                         retrieval::scan_owner(start != 1, t, s);
            f.receivers[f.count++] = o;
            f.token[o] = t;
        }
    }
    for (unsigned r = 0; r < 80; ++r) {
        unsigned o = 30 * (r % 4) + r / 4;
        if (f.token[o] < 8) {
            f.w_owner = o;
            return;
        }
    }
    f.w_owner = 0;
}

inline void finish_fields(IndexInputs &f) {
    if (f.token[f.w_owner] >= 8) return;
    const unsigned at = 64 * f.token[f.w_owner];
    f.scan_w[f.w_owner] = f.result.slice(0, at, at + 64);
}

template <class Read>
inline void bind_inputs(IndexInputs &f, Read read) {
    if (f.c1) {
        for (unsigned o = 0; o < 120; ++o)
            if (f.rank[o] % 2) f.sine[o] = read("Indexer.QB.sine", o, 4096);
        for (unsigned o = 0; o < 120; ++o)
            if (f.rank[o] % 2) f.cosine[o] = read("Indexer.QB.cosine", o, 4096);
    } else {
        for (unsigned o = 0; o < 120; ++o)
            if (f.token[o] < 8) f.angles[o] = read("Indexer.Post.angles", o, 512);
    }
}

template <class Read>
inline void bind_weight_outputs(IndexInputs &f, Read read) {
    f.result = read("Indexer.W.result", f.w_owner, 512);
    for (unsigned o = 0; o < 120; ++o)
        if (f.token[o] < 8 && o != f.w_owner) f.scan_w[o] = read("Indexer.Post.wrow", o, 64);
}

inline Tensor field(Tensor v, unsigned k, unsigned bytes) {
    if (v.nbytes() != bytes || !v.is_contiguous || v.dtype != DataType::UINT8)
        throw std::invalid_argument("invalid Indexer field");
    auto win = rt_wse_local_sram(k);
    indexer_head_weights::field_offset(win.base, win.bytes, v.buffer.addr + v.start_offset, bytes, bytes, 4);
    return v;
}

inline void decode_columns(IndexInputs &f, const ChipTaskArgs &root, unsigned first, unsigned count) {
    const auto end = first + count;
    if (first > root.tensor_count() || count > root.tensor_count() - first ||
        count != (f.c1 ? 64 + 2 * f.count : 3 * f.count) + (f.token[f.w_owner] >= 8))
        throw std::invalid_argument("invalid Indexer column count");
    auto read = [&](const char *, unsigned o, unsigned bytes) {
        if (first >= end) throw std::invalid_argument("short Indexer fields");
        return field(root.tensor(first++).ref(), core(o), bytes);
    };
    bind_inputs(f, read);
    for (unsigned o = 0; o < 120; ++o)
        if (f.token[o] < 8) f.scan_q[o] = read("Indexer.Post.record", o, 2176);
    bind_weight_outputs(f, read);
    finish_fields(f);
}

inline void decode_fields(
    IndexInputs &f, const ChipTaskArgs &root, unsigned first, bool long_context, bool remapped = false,
    unsigned start = 131064
) {
    configure(f, false, long_context ? start : 1, false, remapped);
    decode_columns(f, root, first, 3 * f.count + (f.token[f.w_owner] >= 8));
}

inline void
decode_c1(IndexInputs &f, const ChipTaskArgs &root, unsigned first, unsigned count, unsigned start, bool rescan) {
    configure(f, true, start, rescan);
    decode_columns(f, root, first, count);
}

inline Tensor transform_input(Tensor v, unsigned physical_core, bool encoded = false) {
    if (encoded) {
        if ((v.buffer.addr + v.start_offset) % 64) throw std::invalid_argument("unaligned Post matrix");
        return field(v, physical_core, 32768);
    }
    if (v.dtype != DataType::BFLOAT16 || !v.is_contiguous || v.nbytes() != 32768)
        throw std::invalid_argument("Expected contiguous Hadamard transpose");
    auto win = rt_wse_local_sram(physical_core);
    indexer_head_weights::field_offset(win.base, win.bytes, v.buffer.addr + v.start_offset * 2, 32768, 32768, 64);
    return v;
}

// The K owner borrows the first matrix on L20 even when its Core has no Post row.
inline void
decode_transform(IndexInputs &f, const ChipTaskArgs &root, unsigned first, unsigned count, unsigned mode, bool full) {
    if (!f.c1 || mode > 2 || first > root.tensor_count() || count > root.tensor_count() - first ||
        count != (mode == 2 ? f.count + unsigned(full && f.token[0] >= 8) : 0))
        throw std::invalid_argument("Invalid C1 transform deployment");
    f.transform = mode;
    if (mode == 2)
        for (unsigned o = 0; o < 120; ++o)
            if (f.token[o] < 8 || (full && o == 0)) {
                const auto &v = root.tensor(first++).ref();
                f.ht[o] = transform_input(v, core(o), f.count == 16 && f.token[o] < 8);
            }
}

template <class Row>
inline void bind_graph(IndexInputs &f, const Row &row) {
    f.query_cores = row.query;
    f.managed = row.managed;
    f.fused_index = row.variant.fused_index();
    configure(f, row.variant.c1(), row.start, row.variant.rescan());
    auto read = [&](const char *name, unsigned o, unsigned bytes) {
        return field(row(name, core(o)), core(o), bytes);
    };
    if constexpr (Row::raw_index_angles) {
        f.cs = row("Indexer.cs", 0);
        if (!f.cs.is_contiguous || f.cs.dtype != DataType::FLOAT32 || f.cs.ndims != 3 || f.cs.shapes[0] != 8 ||
            f.cs.shapes[1] != 32 || f.cs.shapes[2] != 2)
            throw std::invalid_argument("expected FP32 Indexer angles [8,32,2]");
    } else bind_inputs(f, read);
    if constexpr (Row::observe_index_weights) bind_weight_outputs(f, read);
    if (row.transform > 2 || (!f.c1 && row.transform)) throw std::invalid_argument("Invalid graph transform");
    f.transform = row.transform;
    if (f.transform == 2)
        for (unsigned o = 0; o < 120; ++o)
            if (f.token[o] < 8 || (row.variant.full_c1() && o == 0))
                f.ht[o] =
                    transform_input(row("Indexer.Post.hadamard", core(o)), core(o), f.count == 16 && f.token[o] < 8);
    for (unsigned o = 0; o < 120; ++o)
        if (weight_bytes(f, o)) f.models[o] = row.model("index", core(o));
}

inline void decode_host(IndexInputs &f, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, unsigned home) {
    if (scalar + 31 > root.scalar_count()) throw std::invalid_argument("short QW placement");
    f.independent = true;
    const unsigned profile = root.scalar<unsigned>(scalar++);
    f.c1 = !(profile & 1);
    f.transform = profile >> 1;
    if (f.transform > 2 || (!f.c1 && f.transform)) throw std::invalid_argument("Invalid independent Q transform");
    f.count = 120;
    f.w_owner = 120;
    f.rank.fill(64);
    f.token.fill(8);
    std::array<bool, 120> seen{};
    auto item = [&](unsigned base, unsigned i) {
        return unsigned((root.scalar<uint64_t>(base + i / 8) >> (8 * (i % 8))) & 255);
    };
    for (unsigned o = 0; o < 120; ++o) {
        auto k = item(scalar, o);
        if (k >= 120 || seen[k]) throw std::invalid_argument("duplicate QW placement");
        seen[k] = true;
        f.placement[o] = k;
        if (k == home) f.w_owner = o;
    }
    if (f.w_owner == 120) throw std::invalid_argument("missing W owner");
    for (unsigned t = 0; t < 8; ++t)
        for (unsigned s = 0; s < 15; ++s) {
            const unsigned o = item(scalar + 15, 30 * (t / 2) + 3 * (t % 2) + s / 5 + 6 * (s % 5));
            if (o >= 120 || f.token[o] != 8) throw std::invalid_argument("invalid QW receiver");
            f.receivers[t * 15 + s] = o;
            f.token[o] = t;
        }
    scalar += 30;
    auto read = [&](unsigned o, unsigned bytes) {
        if (tensor >= root.tensor_count()) throw std::invalid_argument("short QW fields");
        return field(root.tensor(tensor++).ref(), f.physical(o), bytes);
    };
    for (unsigned r = 0; r < 64; ++r) {
        unsigned o = 30 * (r % 4) + r / 4;
        f.rank[o] = r;
        f.query_owner[r] = o;
        f.query_cores[r] = f.physical(o);
        f.models[o] = read(o, 84480);
        f.qr[r] = read(o, 10560);
    }
    for (unsigned o = 0; o < 120; ++o)
        f.workspace[o] = read(o, workspace_bytes(f, o));
    if (f.c1) {
        for (unsigned o = 0; o < 120; ++o)
            if (f.rank[o] % 2) f.sine[o] = read(o, 4096);
        for (unsigned o = 0; o < 120; ++o)
            if (f.rank[o] % 2) f.cosine[o] = read(o, 4096);
    } else
        for (unsigned o = 0; o < 120; ++o)
            f.angles[o] = read(o, 512);
    if (f.transform) {
        if (tensor + 120 > root.tensor_count()) throw std::invalid_argument("Missing Hadamard panels");
        for (unsigned o = 0; o < 120; ++o)
            f.ht[o] = transform_input(root.tensor(tensor++).ref(), f.physical(o));
    }
    for (unsigned o = 0; o < 120; ++o)
        f.scan_q[o] = read(o, 2176);
    for (unsigned o = 0; o < 120; ++o)
        if (o != f.w_owner) f.scan_w[o] = read(o, 64);
    finish_fields(f);
}
}  // namespace dsv41::indexer_qw
