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
#include "../../../../operators/dspark_projection/kernels/orchestration/orchestration.h"
#include "../../../../operators/embedding/kernels/orchestration/orchestration.h"
#include "../../../../operators/ffn/kernels/orchestration/orchestration.h"
#include "../../../../layers/lm_head/kernels/orchestration/orchestration.h"
#include "../../../../layers/dspark_swa/kernels/orchestration/orchestration.h"

// ── Entry Contracts ───────────────────
namespace dsv41::drafter {
constexpr unsigned DraftFields = 4048;
using draft::Shards;
struct Experts {
    Shards gate_w, bias, external, up_w, down_w, remote, remote_ids, selected, dispatch, packed, hidden, down, x,
        pre_mix, gate_workspace, ffn_workspace;
    unsigned local, requests;
};

struct Fields {
    unsigned n;
    std::array<unsigned, 8> ids;
    projection::Cores dense;
    embedding::Cores cores;
    Shards features, projection_w, gamma, c, projection_ws, head_gamma, h, z;
    embedding::Shards table, embedding_ws, x, mix, head_w, logits, head_ws;
    std::array<dspark_swa::Layer, 3> layers;
    std::array<Experts, 3> moe;

    template <class Stage>
    void experts(unsigned i, Stage stage) const {
        const auto &results = layers[i].tail.hc.results;
        const auto &e = moe[i];
        stage(
            dense, results.post_z, results.xffn, results.ffn_coeff, e.gate_w, e.bias, e.external, e.up_w, e.down_w,
            e.remote, e.remote_ids, e.selected, e.dispatch, e.packed, e.hidden, e.down, e.x, e.pre_mix,
            e.gate_workspace, e.ffn_workspace, e.local, e.requests
        );
    }
};

void decode(Fields &f, const ChipTaskArgs &root);
}  // namespace dsv41::drafter

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::drafter::DraftFields + 30};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) try {
    using namespace dsv41;
    auto fields = std::make_unique<drafter::Fields>();
    auto &f = *fields;
    drafter::decode(f, root);
    projection::preflight(f.features, f.projection_w, f.gamma, f.c, f.projection_ws, f.dense, f.n);
    embedding::preflight(f.table, f.embedding_ws, f.x, f.mix, f.cores, 7, f.ids);
    for (unsigned i = 0; i < 3; ++i)
        f.experts(i, draft::validate);
    const auto &last = f.moe.back();
    output_head::preflight(last.x, last.pre_mix, f.head_gamma, f.head_w, f.h, f.z, f.logits, f.head_ws, f.cores);

    projection::deploy(f.features, f.projection_w, f.gamma, f.c, f.projection_ws, f.dense, f.n);
    embedding::deploy(f.table, f.embedding_ws, f.x, f.mix, f.cores, 7, f.ids);
    dspark_swa::Groups groups;
    for (unsigned i = 0; i < 3; ++i) {
        dspark_swa::orchestrate(std::ref(groups), f.layers[i]);
        f.experts(i, draft::submit);
    }
    output_head::deploy(last.x, last.pre_mix, f.head_gamma, f.head_w, f.h, f.z, f.logits, f.head_ws, f.cores);
} catch (const std::invalid_argument &error) {
    rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", error.what());
}

// ── Argument Decoding ─────────────────
namespace dsv41::drafter {
void decode(Fields &f, const ChipTaskArgs &root) {
    if (root.tensor_count() != DraftFields || root.scalar_count() != 30)
        throw std::invalid_argument("invalid Draft signature");
    f.n = root.scalar<unsigned>(15);
    if (!f.n || f.n > 8) throw std::invalid_argument("invalid Draft history length");
    for (unsigned i = 0; i < 8; ++i)
        f.ids[i] = root.scalar<unsigned>(16 + i);
    dspark_swa::Placement placement{};
    const dspark_swa::Row single{root, 0, 1};
    std::array<embedding::Shards, 3> attention;
    for (unsigned r = 0; r < 120; ++r) {
        const unsigned o = 30 * (r % 4) + r / 4;
        const auto core = unsigned((root.scalar<uint64_t>(r / 8) >> (8 * (r % 8))) & 255);
        if (core != 36 * (r % 4) + r / 4) throw std::invalid_argument("invalid Draft placement");
        f.cores[r] = placement[o] = core;
        const auto score = vocab::score_bytes(r), table = 640 * score;
        f.logits[r] = single.bytes(o, core, score);
        f.embedding_ws[r] = single.bytes(200 + r, core, 24576);
        f.head_ws[r] = single.bytes(320 + r, core, 196608);
        f.x[r] = single.bytes(2856 + r, core, 4096);
        f.mix[r] = single.bytes(2976 + r, core, 128);
        if (r < 80) {
            f.dense[r] = core;
            f.projection_ws[r] = single.bytes(120 + r, core, 16384);
            f.c[r] = single.bytes(2776 + r, core, 1024);
            f.h[r] = single.bytes(3096 + r, core, 1024);
            f.z[r] = single.bytes(3176 + r, core, 1024);
            f.features[r] = single.bytes(3400 + r, core, 245760);
        }
        const auto swa_bytes = dspark_swa::model_bytes(r);
        const auto stride = swa_bytes + (r < 80 ? (247296 + draft::up_bytes(r) + 127) / 128 * 128 : 0);
        const auto model = single.bytes(3928 + r, core, 3 * stride + 2 * table + (r < 80 ? 1966336 : 0));
        for (unsigned i = 0; i < 3; ++i) {
            const auto start = i * stride;
            attention[i][r] = model.slice(0, start, start + swa_bytes);
            if (r >= 80) continue;
            const auto base = start + swa_bytes, up = base + 16896, down = up + draft::up_bytes(r);
            auto &e = f.moe[i];
            e.gate_w[r] = model.slice(0, base, base + 16384);
            e.bias[r] = model.slice(0, base + 16384, up);
            e.up_w[r] = model.slice(0, up, down);
            e.down_w[r] = model.slice(0, down, down + 230400);
        }
        unsigned offset = 3 * stride;
        if (r < 80) {
            f.projection_w[r] = model.slice(0, offset, offset + 1966080);
            f.gamma[r] = model.slice(0, offset + 1966080, offset + 1966208);
            offset += 1966208;
        }
        f.table[r] = model.slice(0, offset, offset + table);
        offset += table;
        if (r < 80) {
            f.head_gamma[r] = model.slice(0, offset, offset + 128);
            offset += 128;
        }
        f.head_w[r] = model.slice(0, offset, offset + table);
    }
    for (unsigned i = 0; i < 3; ++i) {
        auto &e = f.moe[i];
        auto &layer = f.layers[i];
        layer.c = f.c;
        e.local = root.scalar<unsigned>(24 + 2 * i);
        e.requests = root.scalar<unsigned>(25 + 2 * i);
        const dspark_swa::Row row{root, i, 3};
        for (unsigned r = 0; r < 80; ++r) {
            const auto core = f.dense[r];
            layer.front.hc.x[r] = i ? f.moe[i - 1].x[r] : f.x[r];
            layer.front.hc.pre_mix[r] = i ? f.moe[i - 1].pre_mix[r] : f.mix[r];
            e.gate_workspace[r] = row.bytes(2296 + r, core, 131072);
            e.ffn_workspace[r] = row.bytes(2376 + r, core, 65536);
            const auto route = row.bytes(2456 + r, core, 232, true);
            e.selected[r] = route.slice(0, 0, 192);
            e.dispatch[r] = route.slice(0, 192, 232);
            e.packed[r] = row.bytes(2536 + r, core, r < 60 ? 42240 : 64, true);
            const auto result = row.bytes(2616 + r, core, 40064);
            e.hidden[r] = result.slice(0, 0, 38016);
            e.down[r] = result.slice(0, 38016, 40064);
            const auto out = row.bytes(2696 + r, core, 4224);
            e.x[r] = out.slice(0, 0, 4096);
            e.pre_mix[r] = out.slice(0, 4096, 4224);
            e.external[r] = row.bytes(3480 + r, core, 5280);
            const auto remote = row.bytes(3560 + r, core, 3168);
            e.remote[r] = remote.slice(0, 0, 3072);
            e.remote_ids[r] = remote.slice(0, 3072, 3168);
        }
        dspark_swa::decode_fields(layer, row, {440, 1200, 3256, 3640, 3720}, placement, f.n, attention[i]);
    }
}
}  // namespace dsv41::drafter
