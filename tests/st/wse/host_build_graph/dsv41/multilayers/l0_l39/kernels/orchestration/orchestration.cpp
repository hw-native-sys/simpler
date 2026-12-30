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
#include "backbone_layout.h"
#include "../../../../layers/l0_swa/kernels/orchestration/orchestration.h"
#include "../../../../layers/l2_c2_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l3_c2_reuse/kernels/orchestration/orchestration.h"
#include "../../../../layers/l20_c1_full/kernels/orchestration/orchestration.h"
#include "../../../../layers/l24_c1_reindex/kernels/orchestration/orchestration.h"
#include "../../../../layers/l25_c1_reuse/kernels/orchestration/orchestration.h"
#include "../../../../operators/dspark_target_hidden/kernels/orchestration/orchestration.h"
#include <cstdio>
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
    static_assert(External + 120 <= wse::ChipArgLimits::kMaxSignatureArgs);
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
    Fields parents;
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
            if (first < end) throw std::invalid_argument("overlapping backbone SRAM");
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
        if (ends.at(key) != parent.nbytes()) throw std::invalid_argument("unused backbone segment");
}

template <class F>
void connect(F &f, Layer &layer, const Row &row, const ffn::Activation *previous) {
    layer.engram = row.engram;
    bind_graph(f, row);
    const auto n = row.layer;
    auto &wo = f.tail.wo;
    auto &experts = f.tail.experts;
    wo.pack_group = 0;
    wo.projection_group = 6;
    wo.hc_group = 5;
    wo.projection_kernel = n >= 2 && n <= 20 ? 247 : 101;
    experts.gate_kernel = n < 2 || n >= 20 ? 252 : 238;
    experts.projection_kernel = n >= 20 ? 245 : 248;
    experts.score_group = 5;
    experts.dispatch_group = 4;
    f.fa.publication = 2;
    auto &out = layer.output;
    out.group = 3;
    f.front.hc.mask = !previous ? 0 : (row.engram ? 2 : 3);
    for (unsigned b = 0; b < 64; ++b)
        f.front.rotation[b] = row("rotation", row.pack[b]);
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = 36 * (r % 4) + r / 4;
        auto &front = f.front;
        auto x = previous ? previous->x[r] : row("first.x", core);
        front.hc.pre_mix[r] = previous ? previous->mix[r] : row("first.pre_mix", core);
        if constexpr (std::is_same_v<F, l0_swa::Fields> || std::is_same_v<F, l2_c2_full::Fields>) {
            if (row.engram) {
                f.lookup.x[r] = x;
                x = f.lookup.y[r] = front.hc.frame[r].slice(0, 0, 4096);
            }
        }
        front.hc.x[r] = x;
        front.residual[r] = previous ? front.hc.frame[r].slice(0, 0, 4096) : x;
        out.post[r] = wo.post_z[r];
        out.coeff[r] = wo.ffn_coeff[r];
        out.remote[r] = row("Combine.remote", core);
        out.x[r] = row("Combine.x", core);
        out.mix[r] = row("Combine.pre_mix", core);
        out.landing[r] = row("Combine.landing", core);
        out.ws[r] = row.workspace("combine", core);
        if constexpr (Capture)
            if (n >= 36 && n <= 38) {
                layer.cores[r] = core;
                layer.features[r] = row("Capture.F", core);
            }
    }
    if constexpr (Capture)
        if (n >= 36 && n <= 38) target_hidden::preflight(out.x, layer.features, layer.cores);
}

Graph decode(const ChipTaskArgs &root) {
    Rows rows;
    Graph layers;
    for (const auto &d : Layers)
        rows.try_emplace(d.layer, d, root);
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
    const ffn::Activation *previous = nullptr;
    for (const auto &[n, row] : rows) {
        auto &layer = *(layers[n] = std::make_unique<Layer>());
        auto &fields = layer.fields;
        if (n < 2) {
            auto &f = std::get<l0_swa::Fields>(fields);
            connect(f, layer, row, previous);
            if (n == 1) l0_swa::validate_private_windows(std::get<l0_swa::Fields>(layers.at(0)->fields).front, f.front);
        } else if (n < 20 && n % 6 == 2) {
            auto &f = fields.emplace<l2_c2_full::Fields>();
            connect(f, layer, row, previous);
            f.cache.pool = homes.at(n);
        } else if (n < 20) {
            auto &f = fields.emplace<c2_reuse::Fields>();
            connect(f, layer, row, previous);
            auto &full = std::get<l2_c2_full::Fields>(layers.at(2 + 6 * ((n - 2) / 6))->fields);
            f.fa.pool = full.cache.pool;
            f.fa.headers = full.scan.headers;
        } else if (n == 20) {
            auto &f = fields.emplace<c1_full::Fields>();
            connect(f, layer, row, previous);
            f.cache.pool = homes.at(20);
        } else {
            auto &full = std::get<c1_full::Fields>(layers.at(20)->fields);
            if (n % 4 == 0) {
                auto &f = fields.emplace<c1_reindex::Fields>();
                connect(f, layer, row, previous);
                f.scan.split_k = full.cache.split_k;
                f.scan.split_s = full.cache.split_s;
                f.scan.split_pages = full.cache.split_pages;
                f.scan.borrow_pages = true;
                f.scan.candidate = full.scan.candidate;
                f.fa.pool = full.cache.pool;
                f.fa.pages[1] = full.cache.main_pages[6].slice(0, 0, 4 * ((f.fa.start + 128) / 128));
            } else {
                auto &f = fields.emplace<c1_reuse::Fields>();
                connect(f, layer, row, previous);
                f.fa.pool = full.cache.pool;
                f.fa.pages[1] = full.cache.main_pages[6].slice(0, 0, 4 * ((f.fa.start + 128) / 128));
                const unsigned source = n / 4 * 4;
                f.fa.headers = source == 20 ? full.scan.headers :
                                              std::get<c1_reindex::Fields>(layers.at(source)->fields).scan.headers;
            }
        }
        previous = &layer.output;
    }
    return layers;
}

// ── Business Orchestration ────────────

void orchestrate(Graph &layers) {
    using Tasks = std::vector<TaskId>;
    using Members = std::vector<wse::GroupEndpoint>;
    auto joined = [](Tasks a, const Tasks &b) {
        for (auto id : b)
            if (std::find(a.begin(), a.end(), id) == a.end()) a.push_back(id);
        return a;
    };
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
    Tasks ready, cache, candidates, selection;
    for (auto &[n, ptr] : layers) {
        auto &layer = *ptr;
        try {
            std::visit(
                [&](auto &f) {
                    using F = std::decay_t<decltype(f)>;
                    Tasks experts;
                    if constexpr (std::is_same_v<F, l0_swa::Fields>) {
                        experts = l0_swa::orchestrate(graph, f, ready, layer.engram);
                    } else if constexpr (std::is_same_v<F, l2_c2_full::Fields>) {
                        if (layer.engram) ready = engram::orchestrate(graph, f.lookup, ready);
                        experts = l2_c2_full::orchestrate_full(graph, f, ready);
                    } else if constexpr (std::is_same_v<F, c2_reuse::Fields>) {
                        experts = c2_reuse::orchestrate_reuse(graph, f, f.fa.pool, ready);
                    } else if constexpr (std::is_same_v<F, c1_full::Fields>) {
                        auto full = c1_full::orchestrate(graph, f, ready);
                        cache = full.cache;
                        candidates = selection = full.selection;
                        experts = full.experts;
                    } else if constexpr (std::is_same_v<F, c1_reindex::Fields>) {
                        auto rescan = c1_reindex::orchestrate(graph, f, ready, joined(cache, candidates));
                        selection = rescan.selection;
                        experts = rescan.experts;
                    } else {
                        experts = c1_reuse::orchestrate(graph, f, ready, joined(cache, selection));
                    }
                    ready = ffn::orchestrate_combine(graph, f.tail.experts, layer.output, experts);
                },
                layer.fields
            );
        } catch (const std::exception &error) {
            throw std::runtime_error("L" + std::to_string(n) + " " + error.what());
        }
        if (ready.empty() || rt_is_fatal()) throw std::runtime_error("missing backbone activation");
        // K230 and the next front end are independent readers of the same Combine.
        if constexpr (Capture)
            if (n >= 36 && n <= 38) target_hidden::deploy(layer.output.x, layer.features, layer.cores, ready);
    }
}
}  // namespace
