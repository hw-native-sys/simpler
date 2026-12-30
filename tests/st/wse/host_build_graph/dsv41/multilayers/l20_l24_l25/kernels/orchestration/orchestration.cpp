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

#include "layout.h"
#include "c1_layout.h"
#include "../../../../layers/l20_c1_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l24_c1_reindex/kernels/orchestration/orchestration.h"
#include "../../../../layers/l25_c1_reuse/kernels/orchestration/orchestration.h"
#include <memory>

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::c1_chain;
struct Chain {
    c1_full::Fields full;
    c1_reindex::Fields reindex;
    c1_reuse::Fields reuse;
    ffn::Activation first, second, third;
};

constexpr bool Single = std::size(Layers) == 1;
void decode(const ChipTaskArgs &root, Chain &chain);
void orchestrate(const c1::Groups &graph, Chain &chain, const c1::Tasks &ready);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = External + (Transform != 0)};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    static_assert(External == 1 + std::size(Columns) && External <= wse::ChipArgLimits::kMaxSignatureArgs);
    static_assert(Single || std::size(Layers) == 3);
    if (root.has_error() || root.tensor_count() != External || root.scalar_count() != (Transform != 0) ||
        (Transform && root.scalar<uint64_t>(0) != Transform))
        throw std::invalid_argument("invalid C1 chain signature");
    auto chain = std::make_unique<Chain>();
    decode(root, *chain);
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> groups;
    const c1::Groups graph = [&](uint32_t id, const std::vector<wse::GroupEndpoint> &members, bool canonical) {
        c1::define_group(groups, id, members, canonical);
    };
    c1::Tasks ready;
    for (uint32_t i = 0; i < root.explicit_dep_count(); ++i)
        ready.push_back(root.explicit_dep(i));

    orchestrate(graph, *chain, ready);
}

// ── Argument Decoding ─────────────────

namespace {
using Rows = std::map<unsigned, Row>;
void bind_columns(const ChipTaskArgs &root, Rows &rows) {
    Fields parents;
    std::map<unsigned, std::map<uint64_t, uint64_t>> ranges;
    unsigned slot = 1;
    for (const auto &spec : Columns) {
        const auto &t = root.tensor(slot).ref();
        const auto win = rt_wse_local_sram(spec.core);
        const auto start = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        if (t.dtype != spec.dtype || t.ndims != spec.rank ||
            !std::equal(spec.shape, spec.shape + spec.rank, t.shapes) ||
            !std::equal(spec.stride, spec.stride + spec.rank, t.strides) || start < win.base ||
            (start - win.base) % 128 || start - win.base > win.bytes || spec.bytes > win.bytes - (start - win.base))
            throw std::invalid_argument("invalid C1 column " + std::to_string(slot));
        if (!ranges[spec.core].emplace(start, start + spec.bytes).second)
            throw std::invalid_argument("duplicate C1 column");
        const Key key{spec.name, spec.core};
        if (!spec.layers) {
            parents.emplace(key, t);
        } else {
            unsigned index = 0;
            for (auto &[n, row] : rows)
                if (spec.layers & (1ull << n))
                    if (!row.values.emplace(key, layer_view(t, spec, index++)).second)
                        throw std::invalid_argument("duplicate layer field");
        }
        ++slot;
    }
    for (const auto &[core, intervals] : ranges) {
        uint64_t end = 0;
        for (const auto &[first, last] : intervals) {
            if (first < end) throw std::invalid_argument("overlapping C1 SRAM");
            end = last;
        }
    }

    // The workspace prefix belongs to K136. Weight slices are disjoint from every communication buffer.
    std::map<Key, uint64_t> ends;
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned core = 36 * (r % 4) + r / 4;
        const Key key{"layer_workspace", core};
        const auto &ws = parents.at(key);
        unsigned offset = 0;
        for (auto &[n, row] : rows) {
            if (offset + 32768 > ws.nbytes() ||
                ws.buffer.addr + ws.start_offset - rt_wse_local_sram(core).base + offset + 32768 > (1u << 27))
                throw std::invalid_argument("invalid Combine workspace");
            row.scratch.emplace(Key{"combine", core}, ws.slice(0, offset, offset + 32768));
            offset += 32768;
        }
        ends[key] = offset;
    }
    for (const auto &s : Segments) {
        const Key key{s.weight ? "ModelWeights" : "layer_workspace", s.core};
        const auto &parent = parents.at(key);
        auto &end = ends[key];
        if (!s.size || s.offset != ((end + 127) & ~uint64_t(127)) || s.offset + s.size > parent.nbytes())
            throw std::invalid_argument("invalid stage segment");
        end = s.offset + s.size;
        auto &row = rows.at(s.layer);
        auto &fields = s.weight ? row.weights : row.scratch;
        if (!fields.emplace(Key{s.stage, s.core}, parent.slice(0, s.offset, end)).second)
            throw std::invalid_argument("duplicate stage segment");
    }
    for (const auto &[key, parent] : parents)
        if (ends.at(key) != parent.nbytes()) throw std::invalid_argument("unused C1 segment");
}

template <class F>
void connect(F &fields, const Row &row, ffn::Activation &output, const ffn::Activation *previous) {
    bind_graph(fields, row);
    const auto layer = row.layer;
    auto &wo = fields.tail.wo;
    wo.projection_kernel = layer == 20 ? 247 : 101;
    wo.pack_group = 0;
    wo.projection_group = row.projection_group;
    wo.hc_group = row.hc_group;
    fields.tail.experts.gate_kernel = 252;
    fields.tail.experts.projection_kernel = 245;
    fields.tail.experts.score_group = row.hc_group;
    fields.tail.experts.dispatch_group = 4;
    output.group = 3;
    // K136 publishes x and pre_mix together. The Layer's own HC reads that exact residual.
    auto &front = fields.front;
    front.hc.mask = previous ? 3 : 0;
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned core = 36 * (r % 4) + r / 4;
        front.hc.x[r] = previous ? previous->x[r] : row("first.x", core);
        front.residual[r] = previous ? front.hc.frame[r].slice(0, 0, 4096) : front.hc.x[r];
        front.hc.pre_mix[r] = previous ? previous->mix[r] : row("first.pre_mix", core);
        output.post[r] = wo.post_z[r];
        output.coeff[r] = wo.ffn_coeff[r];
        output.remote[r] = row("Combine.remote", core);
        output.x[r] = row("Combine.x", core);
        output.mix[r] = row("Combine.pre_mix", core);
        output.landing[r] = row("Combine.landing", core);
        output.ws[r] = row.workspace("combine", core);
    }
}

void decode(const ChipTaskArgs &root, Chain &chain) {
    const auto &pool = root.tensor(0).ref();
    if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[0] != (Single ? 256 : 1024) ||
        pool.shapes[1] != 320 || !pool.is_contiguous)
        throw std::invalid_argument("invalid C1 chain pool");
    Rows rows;
    for (const auto &site : Layers)
        rows.try_emplace(site.layer, site, root).first->second.remapped = Remapped;
    rows.at(20).transform = Transform & 3;
    if constexpr (!Single) rows.at(24).transform = (Transform >> 2) & 3;
    bind_columns(root, rows);
    for (unsigned n : {24u, 25u})
        if (rows.count(n)) {
            for (const auto &[key, tensor] : rows.at(20).values)
                if (key.first == "FA.pages.C1") rows.at(n).values.emplace(key, tensor);
        }
    auto &[full, reindex, reuse, first, second, third] = chain;
    connect(full, rows.at(20), first, nullptr);
    full.cache.pool = pool;
    if constexpr (Single) return;

    // Rescoring reads the original candidate and split pages, while each K138 owns a distinct FA row.
    connect(reindex, rows.at(24), second, &first);
    reindex.scan.split_k = full.cache.split_k;
    reindex.scan.split_s = full.cache.split_s;
    reindex.scan.split_pages = full.cache.split_pages;
    reindex.scan.borrow_pages = true;
    reindex.scan.candidate = full.scan.candidate;
    reindex.fa.pool = pool;
    reindex.fa.pages = full.fa.pages;
    reindex.fa.pages[1] = full.cache.main_pages[6].slice(0, 0, 4 * ((reindex.fa.start + 128) / 128));

    // The reuse layer borrows L20's pool and L24's selection until K134 has completed.
    connect(reuse, rows.at(25), third, &second);
    reuse.fa.pool = pool;
    reuse.fa.pages = reindex.fa.pages;
    reuse.fa.headers = reindex.scan.headers;
    for (unsigned b = 0; b < 80; ++b) {
        const auto core = 36 * (b / 20) + 3 * ((b / 10) % 2) + (b % 10) / 5 + 6 * (b % 5);
        const auto expected = rows.at(24)("C1.fa", core);
        const auto &header = reuse.fa.headers[b];
        if (header.buffer.addr != expected.buffer.addr || header.start_offset != expected.start_offset ||
            header.dtype != DataType::UINT8 || header.nbytes() != 2052)
            throw std::invalid_argument("L25 requires the L24 selection on each FA receiver");
    }
}

// ── Business Orchestration ────────────

void orchestrate(const c1::Groups &graph, Chain &chain, const c1::Tasks &ready) {
    auto &[full, reindex, reuse, first, second, third] = chain;
    const auto producer = c1_full::orchestrate(graph, full, ready);
    const auto x20 = ffn::orchestrate_combine(graph, full.tail.experts, first, producer.experts);
    if constexpr (Single) return;

    // Only the rescan branch needs both the original K writer and the candidate publication.
    const auto next = c1_reindex::orchestrate(graph, reindex, x20, c1::joined(producer.cache, producer.selection));
    const auto x24 = ffn::orchestrate_combine(graph, reindex.tail.experts, second, next.experts);
    const auto experts = c1_reuse::orchestrate(graph, reuse, x24, c1::joined(producer.cache, next.selection));
    ffn::orchestrate_combine(graph, reuse.tail.experts, third, experts);
}
}  // namespace
