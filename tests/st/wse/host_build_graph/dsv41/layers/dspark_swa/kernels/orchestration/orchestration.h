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
#include "../../../../operators/mla_prolog/kernels/orchestration/orchestration.h"
#include "../../../../operators/sparse_attn/kernels/orchestration/orchestration.h"
#include "../../../../operators/hc_ffn/kernels/orchestration/orchestration.h"

#include <map>
#include <memory>
#include <tuple>

namespace dsv41::dspark_swa {
using simpler::hbg::Tensor;
using Placement = std::array<unsigned, 120>;
using Dense = std::array<Tensor, 80>;

// ── Business Types ────────────────────

struct Layer {
    mla_prolog::MlaInputs front{};
    window_qkv::Fields history{};
    sparse_attn::FaInputs fa{};
    hc_ffn::WoHcStages tail{};
    Dense c;
    std::array<Tensor, 40> hist_dst;
    std::array<Tensor, 120> history_workspace;
    Placement ranks;
};

// Both cache branches and all three layers share group 4 for one graph.
struct Groups {
    std::map<unsigned, std::vector<wse::GroupEndpoint>> definitions;
    void operator()(unsigned id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        auto key = [](const auto &m) {
            return std::make_tuple(m.device_id, m.core_id, m.pe_id);
        };
        if (canonical)
            std::sort(members.begin(), members.end(), [&](auto &a, auto &b) {
                return key(a) < key(b);
            });
        auto &prior = definitions[id];
        if (!prior.empty() &&
            std::equal(prior.begin(), prior.end(), members.begin(), members.end(), [&](auto &a, auto &b) {
                return key(a) == key(b);
            }))
            return;
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("Draft group declaration failed");
        prior = std::move(members);
    }
};

struct Columns {
    unsigned window, hc, qr, slots, rotation;
};

// ── Business Orchestration ────────────

inline void orchestrate(const mla_prolog::Groups &graph, Layer &layer) {
    auto &h = layer.history;
    mla_prolog::deliver_context(layer.c, layer.hist_dst, layer.history_workspace, layer.ranks);

    const auto kv = window_qkv::project_kv(graph, h, layer.hist_dst, {});
    const auto computed = window_qkv::compute(graph, h, kv);
    const auto written = window_qkv::replicate(graph, h, computed);
    const auto ready = mla_prolog::orchestrate(graph, layer.front, written);
    const auto attended = sparse_attn::orchestrate(graph, layer.fa, ready);
    hc_ffn::orchestrate_wo_hc(graph, layer.tail, attended);
}

// ── Field Decoding ────────────────────

inline unsigned model_bytes(unsigned rank) {
    unsigned t = rank / 4;
    return (t < 20 ? 227328 : 135168) + (t < 16 ? 1892352 : 0) + (20 <= t && t < 28 ? 512 : 0) + (t % 3 == 2 ? 0 : 128);
}

struct Row {
    const ChipTaskArgs &root;
    unsigned index, count;

    Tensor
    field(unsigned slot, unsigned core, DataType type, std::initializer_list<unsigned> dims, unsigned pitch = 0) const {
        const auto &v = root.tensor(slot).ref();
        const auto sram = rt_wse_local_sram(core);
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (v.dtype != type || !v.is_device_memory() || v.ndims != dims.size() ||
            !std::equal(dims.begin(), dims.end(), v.shapes) || addr < sram.base || addr - sram.base >= sram.bytes ||
            (pitch ? v.strides[0] != pitch || v.strides[1] != 1 : !v.is_contiguous))
            throw std::invalid_argument("invalid Draft field " + std::to_string(slot));
        const auto size = pitch ? (count - 1) * pitch + v.shapes[1] : v.nbytes();
        if (size > sram.bytes - (addr - sram.base)) throw std::invalid_argument("Draft field outside SRAM");
        return v;
    }

    Tensor bytes(unsigned slot, unsigned core, unsigned size, bool strided = false) const {
        const auto pitch = (size + 127) / 128 * 128;
        if (strided && count > 1) {
            const auto v = field(slot, core, DataType::UINT8, {count, size}, pitch);
            return v.slice(0, index, index + 1).reshape(&size, 1);
        }
        const auto v = field(slot, core, DataType::UINT8, {(count - 1) * pitch + size});
        return v.slice(0, index * pitch, index * pitch + size);
    }

    Tensor native(unsigned slot, unsigned core, DataType dtype, std::initializer_list<unsigned> dims) const {
        if (count == 1) return field(slot, core, dtype, dims);
        const auto &v = root.tensor(slot).ref();
        if (v.ndims != dims.size() + 1 || v.shapes[0] != count || !v.is_contiguous ||
            !std::equal(dims.begin(), dims.end(), v.shapes + 1) || v.dtype != dtype)
            throw std::invalid_argument("invalid Draft layer axis");
        const auto win = rt_wse_local_sram(core);
        const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
        if (!v.is_device_memory() || addr < win.base || addr - win.base >= win.bytes ||
            v.nbytes() > win.bytes - (addr - win.base))
            throw std::invalid_argument("misplaced Draft field");
        return v.slice(0, index, index + 1).reshape(dims.begin(), dims.size());
    }
};

inline void decode_fields(
    Layer &layer, const Row &row, Columns col, const Placement &cores, unsigned n,
    const std::array<Tensor, 120> &weights
) {
    auto &front = layer.front;
    auto &h = layer.history;
    auto &q = front.w;
    auto &fa = layer.fa;
    auto &[pack, wo, hc] = layer.tail;
    mla_prolog::configure(front, mla_prolog::Draft, cores);
    front.root = &row.root;
    front.hc.track_inputs = true;
    hc.track_outputs = true;
    h.deployment = q.deployment;
    h.separate = true;
    h.track_hidden = true;
    h.compensated = false;
    h.valid_rows = n;
    q.valid_rows = 7;
    fa.swa = fa.draft = true;
    fa.cores = cores;
    pack.local_packets = false;
    pack.group = 0;
    wo.group = 5;
    hc.group = 6;
    constexpr auto bf = DataType::BFLOAT16, fp = DataType::FLOAT32, u32 = DataType::UINT32;
    const auto w = col.window, a = col.hc;
    for (unsigned o = 0; o < 120; ++o) {
        const unsigned core = cores[o], r = 4 * (o % 30) + o / 30;
        layer.ranks[r] = core;
        h.workspace[o] = row.bytes(w + 80 + o, core, 24576);
        q.workspace[o] = row.bytes(w + 200 + o, core, 24576);
        front.q_workspace[o] = row.bytes(w + 320 + o, core, 100352);
        front.hidden_workspace[o] = row.bytes(w + 440 + o, core, 4096);
        layer.history_workspace[r] = row.bytes(w + 560 + r, core, 2048);
        if (o % 3 == 2) {
            const auto mask = row.native(col.qr + 104 + o / 3, core, u32, {2});
            h.mask[o / 3] = mask.slice(0, 0, 1);
            q.mask[o / 3] = mask.slice(0, 1, 2);
        } else {
            const unsigned end = model_bytes(r);
            fa.models[o] = weights[r].slice(0, end - 128, end);
        }
    }
    for (unsigned b = 0; b < 80; ++b) {
        const unsigned j = mla_prolog::receiver_index(b), o = sparse_attn::owner(b), core = cores[o];
        if (row.count == 1) q.window[j] = row.field(w + j, core, DataType::UINT8, {256, 544});
        else {
            const unsigned shape[] = {256, 544};
            q.window[j] = row.bytes(w + j, core, 139264).reshape(shape, 2);
        }
        h.window[j] = q.window[j];
        const auto slots = row.native(col.slots + j, core, u32, {16});
        h.slots[j] = slots.slice(0, 0, 8);
        q.slots[j] = slots.slice(0, 8, 16);
        front.compact[b] = row.native(w + 680 + j, core, bf, {32, 512});
        const auto frame = row.bytes(a + 368 + j, core, o % 30 < 6 ? 282752 : 209024);
        fa.workspace[o] = frame.slice(0, 0, sparse_attn::workspace_bytes(o));
        fa.request[b] = row.bytes(col.rotation + 128 + j, core, o % 30 < 18 ? 680 : 676);
        if (b % 5 == 0) fa.result[b / 5] = frame.slice(0, 249984, 282752);
    }
    for (unsigned r = 0; r < 40; ++r) {
        const unsigned core = layer.ranks[80 + r];
        const auto &model = weights[80 + r];
        h.kv[r] = row.bytes(a + 160 + r, core, 70720);
        q.kv[r] = row.bytes(a + 200 + r, core, 70720);
        h.kv_weight[r] = model.slice(0, 0, 67584);
        q.kv_weight[r] = model.slice(0, 67584, 135168);
        layer.hist_dst[r] = row.bytes(a + 1056 + r, core, 2048);
        front.hidden[r] = row.bytes(col.qr + 64 + r, core, 2048);
        if (r < 32) {
            const unsigned j = q.deployment.shard_index(r), k = 24 * (r % 4) + 16 + r / 4;
            h.shard[j] = row.bytes(a + 304 + r, core, 136);
            q.shard[j] = row.bytes(a + 336 + r, core, 136);
            h.rotation[k] = row.native(col.rotation + r, core, fp, {8, 32, 2});
            q.rotation[k] = row.native(col.rotation + 32 + r, core, fp, {8, 32, 2});
            h.gamma[r] = model.slice(0, 135168, 135424);
            q.gamma[r] = model.slice(0, 135424, 135680);
        }
    }
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = layer.ranks[r];
        const auto &model = weights[r];
        front.hc.frame[r] = row.bytes(a + r, core, 215040);
        front.hc.weights[r] = model.slice(0, 0, 193920);
        q.qa_gamma[r] = model.slice(0, 193920, 194176);
        q.packet[r] = row.bytes(a + 80 + r, core, 132, true);
        wo.arenas[r] = row.bytes(a + 576 + r, core, r < 64 ? 313344 : 149504);
        wo.cores[r] = core;
        wo.projection[r] = 64;
        wo.attention[r] = row.native(a + 656 + r, core, bf, {8, 64});
        hc.weights[r] = model.slice(0, 194176, 227264);
        hc.workspace[r] = row.bytes(a + 736 + r, core, 65536);
        hc.results.post_z[r] = row.native(a + 816 + r, core, bf, {8, 4, 64});
        hc.results.xffn[r] = row.native(a + 896 + r, core, bf, {8, 64});
        hc.results.ffn_coeff[r] = row.native(a + 976 + r, core, fp, {8, 24});
        if (r < 64) {
            unsigned i = q.deployment.query_index(r);
            q.query[i] = row.native(a + 240 + r, core, bf, {8, 512});
            q.query_weight[r] = model.slice(0, 227328, 903168);
            q.rotation[q.deployment.rotation_index(r)] = row.native(col.rotation + 64 + r, core, fp, {8, 32, 2});
            front.qr[r] = row.bytes(col.qr + r, core, 10560, true);
            pack.io[i] = row.bytes(a + 448 + r, core, 41984);
            pack.workspace[i] = row.bytes(a + 512 + r, core, 65536);
            wo.projection[r] = 32 * ((i % 16) / 8) + 8 * (i / 16) + i % 8;
            wo_projection::stage::bind_pack(wo.fields[r], pack.io[i]);
            wo_projection::stage::bind_weights(wo.fields[r], model.slice(0, 903168, 2119680));
        }
    }
    mla_prolog::bind_outputs(front);
    fa.compact = front.compact;
    fa.window = front.window;
    pack.cores = front.pack_cores;
    pack.rotation = front.rotation;
    pack.fa.assign(fa.result.begin(), fa.result.end());
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = layer.ranks[r];
        const auto sram = rt_wse_local_sram(core);
        const auto &x = front.hc.x[r], &pre = front.hc.pre_mix[r], &c = layer.c[r];
        mla_prolog::workspace_offset(sram, x, pre, 4096, 128, 4);
        mla_prolog::workspace_offset(sram, pre, c, 128, 1024, 2);
        mla_prolog::workspace_offset(sram, x, c, 4096, 1024, 2);
        hc.activations[r] = {front.residual[r], wo.attention[r], front.coeff[r]};
        const auto offset = hc.workspace[r].buffer.addr + hc.workspace[r].start_offset - sram.base;
        hc.placement[r] = core | (uint64_t(offset) << 32);
    }
    mla_prolog::preflight_context(layer.c, layer.hist_dst, layer.history_workspace, layer.ranks);
}

}  // namespace dsv41::dspark_swa
