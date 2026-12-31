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
#include "../../../../layers/l20_c1_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l24_c1_reindex/kernels/orchestration/orchestration.h"
#include "../../../../layers/l25_c1_reuse/kernels/orchestration/orchestration.h"
#include "c1_layout.h"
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
void orchestrate(const c1::Groups &graph, Chain &chain);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = External + (Transform != 0)};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    static_assert(External == 1 + std::size(Columns) && External <= wse::ChipArgLimits::kMaxTensorArgs);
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
    orchestrate(graph, *chain);
}

// ── Argument Decoding ─────────────────

namespace {
using Rows = std::map<unsigned, Row>;
void bind_columns(const ChipTaskArgs &root, Rows &rows) {
    c1::StageColumns parents;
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
            const bool weight = key.first == "ModelWeights";
            if ((!weight && key.first != "layer_workspace") || !parents.emplace(std::pair{weight, spec.core}, t).second)
                throw std::invalid_argument("invalid stage column");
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

    c1::partition_columns(parents, Budgets, [&](const StageBudget &s, const Tensor &view) {
        auto &row = rows.at(s.layer);
        auto &fields = s.weight ? row.weights : row.scratch;
        if (!fields.emplace(Key{s.stage, s.core}, view).second) throw std::invalid_argument("duplicate stage budget");
    });
}

void decode(const ChipTaskArgs &root, Chain &chain) {
    const auto &pool = root.tensor(0).ref();
    if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[0] != (Single ? 256 : 1024) ||
        pool.shapes[1] != 320 || !pool.is_contiguous)
        throw std::invalid_argument("invalid C1 chain pool");
    Rows rows;
    for (const auto &site : Layers)
        rows.try_emplace(site.layer, site).first->second.remapped = Remapped;
    rows.at(20).transform = Transform & 3;
    if constexpr (!Single) rows.at(24).transform = (Transform >> 2) & 3;
    bind_columns(root, rows);
    for (unsigned n : {24u, 25u})
        if (rows.count(n)) {
            for (const auto &[key, tensor] : rows.at(20).values)
                if (key.first == "FA.pages.C1") rows.at(n).values.emplace(key, tensor);
        }
    auto &[full, reindex, reuse, first, second, third] = chain;
    bind_graph(full, rows.at(20), nullptr, first, layers::plan_scan_targets(rows.at(20)));
    c1_full::bind_pool(full, pool);
    if constexpr (Single) return;

    // Rescoring reads the original candidate and split pages, while each K138 owns a distinct FA row.
    bind_graph(reindex, rows.at(24), &first, second, layers::plan_scan_targets(rows.at(24)));
    const auto history = c1_full::history(full);
    c1_reindex::bind_history(reindex, history);

    // The reuse layer borrows L20's pool and L24's selection until K134 has completed.
    bind_graph(reuse, rows.at(25), &second, third);
    c1_reuse::bind_history(reuse, history, c1_reindex::selection(reindex));
    c1_reuse::validate_selection(reuse, rows.at(24));
}

// ── Business Orchestration ────────────

void orchestrate(const c1::Groups &graph, Chain &chain) {
    auto &[full, reindex, reuse, first, second, third] = chain;
    c1_full::orchestrate(graph, full);
    ffn::orchestrate_combine(graph, full.tail.experts, first);
    if constexpr (Single) return;
    c1_reindex::orchestrate(graph, reindex);
    ffn::orchestrate_combine(graph, reindex.tail.experts, second);
    c1_reuse::orchestrate(graph, reuse);
    ffn::orchestrate_combine(graph, reuse.tail.experts, third);
}
}  // namespace
