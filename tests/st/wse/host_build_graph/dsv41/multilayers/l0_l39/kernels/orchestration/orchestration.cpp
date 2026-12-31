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
#include "../../../../layers/l0_swa/kernels/orchestration/orchestration.h"
#include "../../../../layers/l2_c2_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l3_c2_reuse/kernels/orchestration/orchestration.h"
#include "../../../../layers/l20_c1_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l24_c1_reindex/kernels/orchestration/orchestration.h"
#include "../../../../layers/l25_c1_reuse/kernels/orchestration/orchestration.h"
#include "../../../../operators/dspark_target_hidden/kernels/orchestration/orchestration.h"
#include <cstdio>
#include "backbone_layout.h"
#include <memory>
#include <variant>

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
using namespace dsv41::backbone;
using Family = std::variant<
    l0_swa::Fields, l2_c2_full::Fields, c2_reuse::Fields, c1_full::Fields, c1_reindex::Fields, c1_reuse::Fields>;
struct Layer {
    bool engram = false;
    Family fields;
    ffn::Activation output;
    target_hidden::Shards features;
    target_hidden::Cores cores;
};
using Graph = std::map<unsigned, std::unique_ptr<Layer>>;
Graph decode(const ChipTaskArgs &root);
void orchestrate(Graph &layers);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = External + 120};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) try {
    static_assert(External == std::size(Pools) + std::size(Columns));
    static_assert(External + 120 <= wse::ChipArgLimits::kMaxTensorArgs);
    if (root.has_error() || root.tensor_count() != External + 120 || root.scalar_count())
        throw std::invalid_argument("invalid backbone signature");
    rt_wse_bind_sram(External);
    if (rt_is_fatal()) throw std::runtime_error("missing receiver pools");
    auto layers = decode(root);
    orchestrate(layers);
} catch (const std::exception &error) {
    std::fprintf(stderr, "DSv4.1 backbone preparation failed with %s\n", error.what());
    throw;
}

// ── Argument Decoding ─────────────────

namespace {
using Rows = std::map<unsigned, Row>;
void bind_columns(const ChipTaskArgs &root, Rows &rows) {
    c1::StageColumns parents;
    std::map<unsigned, std::map<uint64_t, uint64_t>> ranges;
    // Entry storage presents every external operand as an input. Host directions belong to the registration.
    unsigned slot = std::size(Pools);
    for (const auto &spec : Columns) {
        const auto &t = root.tensor(slot).ref();
        const auto win = rt_wse_local_sram(spec.core);
        const auto start = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        if (t.dtype != spec.dtype || t.ndims != spec.rank ||
            !std::equal(spec.shape, spec.shape + spec.rank, t.shapes) ||
            !std::equal(spec.stride, spec.stride + spec.rank, t.strides) || start < win.base ||
            (start - win.base) % 128 || start - win.base > win.bytes || spec.bytes > win.bytes - (start - win.base))
            throw std::invalid_argument("invalid backbone column " + std::to_string(slot));
        if (!ranges[spec.core].emplace(start, start + spec.bytes).second)
            throw std::invalid_argument("duplicate backbone column");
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
            if (first < end) throw std::invalid_argument("overlapping backbone SRAM");
            end = last;
        }
    }

    c1::partition_columns(parents, Budgets, [&](const StageBudget &s, const Tensor &view) {
        auto &row = rows.at(s.layer);
        auto &fields = s.weight ? row.weights : row.scratch;
        if (!fields.emplace(Key{s.stage, s.core}, view).second) throw std::invalid_argument("duplicate stage budget");
    });
}

template <class F>
void connect(F &f, Layer &layer, const Row &row, const Residual *previous) {
    layer.engram = row.engram;
    if constexpr (std::is_same_v<F, l2_c2_full::Fields> || std::is_same_v<F, c1_full::Fields> ||
                  std::is_same_v<F, c1_reindex::Fields>)
        bind_graph(f, row, previous, layer.output, layers::plan_scan_targets(row));
    else bind_graph(f, row, previous, layer.output);
    const auto n = row.layer;
    if constexpr (Capture)
        if (n >= 36 && n <= 38) {
            for (unsigned r = 0; r < layer.cores.size(); ++r) {
                layer.cores[r] = 36 * (r % 4) + r / 4;
                layer.features[r] = row("Capture.F", layer.cores[r]);
            }
            target_hidden::preflight(layer.output.x, layer.features, layer.cores);
        }
}

Graph decode(const ChipTaskArgs &root) {
    Rows rows;
    Graph layers;
    for (const auto &d : Layers)
        rows.try_emplace(d.layer, d);
    bind_columns(root, rows);
    for (auto &[n, row] : rows)
        row.engram = row.values.count({"Engram.image_mask", 0}) != 0;
    std::map<unsigned, Tensor> homes;
    for (unsigned i = 0; i < std::size(Pools); ++i) {
        const auto &t = root.tensor(i).ref();
        if (t.dtype != DataType::UINT8 || t.ndims != 2 || t.shapes[0] != (rows.at(Pools[i]).start == 640 ? 768 : 256) ||
            t.shapes[1] != 320 || !t.is_contiguous)
            throw std::invalid_argument("invalid compressed pool");
        const auto address = t.buffer.addr + t.start_offset;
        for (const auto &[producer, home] : homes) {
            const auto other = home.buffer.addr + home.start_offset;
            if (address < other + home.nbytes() && other < address + t.nbytes())
                throw std::invalid_argument("compressed pools share a physical interval");
        }
        homes.emplace(Pools[i], t);
    }

    // Activation follows execution order. The cache and the most recent selection have independent lifetimes.
    const Residual *previous = nullptr;
    for (const auto &[n, row] : rows) {
        auto &layer = *(layers[n] = std::make_unique<Layer>());
        auto &fields = layer.fields;
        const auto family = row.variant.family;
        if (family == variants::Family::swa) {
            auto &f = std::get<l0_swa::Fields>(fields);
            connect(f, layer, row, previous);
            if (n == 1) l0_swa::validate_private_windows(std::get<l0_swa::Fields>(layers.at(0)->fields), f);
        } else if (family == variants::Family::c2_full) {
            auto &f = fields.emplace<l2_c2_full::Fields>();
            connect(f, layer, row, previous);
            l2_c2_full::bind_pool(f, homes.at(n));
        } else if (family == variants::Family::c2_reuse) {
            auto &f = fields.emplace<c2_reuse::Fields>();
            connect(f, layer, row, previous);
            const auto source = 2 + 6 * ((n - 2) / 6);
            const auto &full = std::get<l2_c2_full::Fields>(layers.at(source)->fields);
            c2_reuse::bind_history(f, homes.at(source), l2_c2_full::selection(full));
        } else if (family == variants::Family::c1_full) {
            auto &f = fields.emplace<c1_full::Fields>();
            connect(f, layer, row, previous);
            c1_full::bind_pool(f, homes.at(20));
        } else {
            auto &full = std::get<c1_full::Fields>(layers.at(20)->fields);
            if (family == variants::Family::c1_reindex) {
                auto &f = fields.emplace<c1_reindex::Fields>();
                connect(f, layer, row, previous);
                c1_reindex::bind_history(f, c1_full::history(full));
            } else {
                auto &f = fields.emplace<c1_reuse::Fields>();
                connect(f, layer, row, previous);
                const unsigned source = n / 4 * 4;
                const auto &selection =
                    source == 20 ? c1_full::selection(full) :
                                   c1_reindex::selection(std::get<c1_reindex::Fields>(layers.at(source)->fields));
                c1_reuse::bind_history(f, c1_full::history(full), selection);
            }
        }
        previous = &layer.output;
    }
    return layers;
}

// ── Business Orchestration ────────────

void orchestrate(Graph &layers) {
    using Members = std::vector<wse::GroupEndpoint>;
    std::map<uint32_t, Members> groups;
    // Canonical membership is independent of the business rank order in each leaf table.
    auto graph = [&](uint32_t id, const Members &requested, bool canonical) {
        Members members = requested;
        auto key = [](const auto &m) {
            return std::make_tuple(m.device_id, m.core_id, m.pe_id);
        };
        if (canonical)
            std::sort(members.begin(), members.end(), [&](auto &a, auto &b) {
                return key(a) < key(b);
            });
        const auto it = groups.find(id);
        if (it != groups.end() &&
            std::equal(members.begin(), members.end(), it->second.begin(), it->second.end(), [&](auto &a, auto &b) {
                return key(a) == key(b);
            }))
            return;
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("backbone group declaration failed");
        groups[id] = std::move(members);
    };
    for (auto &[n, ptr] : layers) {
        auto &layer = *ptr;
        try {
            std::visit(
                [&](auto &f) {
                    using F = std::decay_t<decltype(f)>;
                    if constexpr (std::is_same_v<F, l0_swa::Fields>) l0_swa::orchestrate(graph, f, layer.engram);
                    else if constexpr (std::is_same_v<F, l2_c2_full::Fields>)
                        l2_c2_full::orchestrate_full(graph, f, layer.engram);
                    else if constexpr (std::is_same_v<F, c2_reuse::Fields>) c2_reuse::orchestrate_reuse(graph, f);
                    else orchestrate(graph, f);
                    ffn::orchestrate_combine(graph, f.tail.experts, layer.output);
                },
                layer.fields
            );
        } catch (const std::exception &error) {
            throw std::runtime_error("L" + std::to_string(n) + " " + error.what());
        }
        if (rt_is_fatal()) throw std::runtime_error("missing backbone activation");
        // K230 and the next front end are independent readers of the same Combine.
        if constexpr (Capture)
            if (n >= 36 && n <= 38) target_hidden::deploy(layer.output.x, layer.features, layer.cores);
    }
}
}  // namespace
