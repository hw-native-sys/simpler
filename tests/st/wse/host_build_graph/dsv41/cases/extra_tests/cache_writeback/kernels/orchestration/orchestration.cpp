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
#include "orchestration.h"
#include "../../../../../operators/c1_compressor/kernels/orchestration/orchestration.h"
#include "../../../../../operators/c2_compressor/kernels/orchestration/orchestration.h"
#include "../../../../../operators/indexer_qw/kernels/orchestration/orchestration.h"
#include "../../../../../operators/retrieval/kernels/orchestration/orchestration.h"
#include <map>
#include <tuple>
// ── Entry Contracts ───────────────────
namespace {
using Members = std::vector<wse::GroupMember>;
auto location(const wse::GroupMember &ep) { return std::tie(ep.core_id, ep.pe_id); }
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.scalar_count() < 5 || root.tensor_count() < 24) throw std::invalid_argument("missing cache controls");
    unsigned tensor = 24, scalar = 5;
    auto replicas = root.scalar<uint64_t>(4);
    const unsigned rows = root.scalar<unsigned>(0), batches = root.scalar<unsigned>(1);
    const bool compressed = root.scalar<unsigned>(2), scan = root.scalar<unsigned>(3);
    if ((rows != 4 && rows != 8) || !batches || batches > 2) throw std::invalid_argument("invalid cache chain");
    // Reused groups retain their declared order unless the leaf requests canonical membership.
    std::map<uint32_t, Members> groups;
    auto graph = [&](uint32_t id, Members members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](auto &a, auto &b) {
                return location(a) < location(b);
            });
        auto previous = groups.find(id);
        if (previous != groups.end() &&
            std::equal(
                members.begin(), members.end(), previous->second.begin(), previous->second.end(), [](auto &a, auto &b) {
                    return location(a) == location(b);
                }
            ))
            return;
        if (!rt_is_fatal()) rt_define_wse_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("cache group declaration failed");
        groups[id] = std::move(members);
    };

    if (compressed) {
        // K.X is the only writable prefix. Row owners follow physical placement, not logical K rank.
        std::vector<simpler::hbg::Tensor> prefixes;
        const unsigned header = rows == 8 ? 5 : 7;
        const auto lo = root.scalar<uint64_t>(scalar + 3), hi = root.scalar<uint64_t>(scalar + 4);
        unsigned first = tensor + 80 * (2 + batches) + 1;
        unsigned controls = scalar + header + 10 * (1 + batches);
        for (unsigned b = 0; b < batches; ++b) {
            if (first + 24 > unsigned(root.tensor_count()) || controls + 10 > unsigned(root.scalar_count()))
                throw std::invalid_argument("missing K batch");
            auto cores = root.scalar<uint64_t>(controls + 9);
            for (unsigned rank = 0; rank < 80; ++rank) {
                if (!((rank < 64 ? lo : hi) >> (rank % 64) & 1)) continue;
                auto core = (root.scalar<uint64_t>(scalar + header + rank / 8) >> (8 * (rank % 8))) & 255;
                unsigned i = 0;
                while (i < 8 && ((cores >> (8 * i)) & 255) != core)
                    ++i;
                if (i == 8) throw std::invalid_argument("prefix owner outside K group");
                const auto &x = root.tensor(first + 3 * i + 1).ref();
                prefixes.push_back(x.slice(0, 0, rows));
            }
            const bool direct = root.scalar<unsigned>(controls + 6);
            first += 24 + (direct ? 0 : compressor_writeback::Writeback::Count);
            controls += 10 + (direct ? 0 : compressor_writeback::Writeback::PageWords);
        }
        if (rows == 8) c1_compressor::submit_direct(graph, root, tensor, scalar, prefixes);
        else c2_compressor::submit_direct(graph, root, tensor, scalar, prefixes);
    }
    for (unsigned b = 0; b < batches; ++b) {
        indexer_k::CacheBatch batch{rows};
        indexer_k::submit_pipeline(graph, root, tensor, scalar, &batch);
        if (batch.in_place) continue;
        compressor_writeback::Writeback writeback;
        compressor_writeback::prepare_writeback(
            writeback, graph, root, tensor, scalar, batch.records, replicas, rows, batch.first_row, batch.record_core
        );
        CoreTaskArgs publish;
        publish.launch_spec.set_block_num(writeback.launch.block_args.size());
        publish.launch_spec.set_require_sync_start(true);
        rt_submit_wse_task(compressor_writeback::Kernel, publish, writeback.launch);
        if (rt_is_fatal()) throw std::runtime_error("cache writeback submission failed");
    }
    // Projection can run independently. Scan joins publication and Post.
    if (scan) {
        indexer_qw::IndexInputs index;
        indexer_qw::orchestrate_host(graph, root, tensor, scalar, index);
        retrieval::ScanInputs search;
        const auto sites = root.scalar<uint64_t>(scalar + 3);
        for (unsigned i = 0; i < 8; ++i) {
            unsigned r = compressor_writeback::replica(replicas, (sites >> (8 * i)) & 255);
            search.split_k[i] = root.tensor(3 * r).ref();
            search.split_s[i] = root.tensor(3 * r + 1).ref();
        }
        retrieval::decode_direct(search, root, tensor, scalar);
        // Post stores by its own owner order. Each stripe consumes the publication on its actual core.
        std::array<unsigned, 120> owners;
        owners.fill(120);
        for (unsigned o = 0; o < 120; ++o)
            owners[index.physical(o)] = o;
        for (unsigned o = 0; o < 120; ++o) {
            const auto producer = owners.at(search.cores[o]);
            if (producer >= 120) throw std::invalid_argument("Scan stripe lacks a local Post publication");
            search.scan_q[o] = index.scan_q[producer];
            search.scan_w[o] = index.scan_w[producer];
        }
        retrieval::orchestrate(graph, search);
    }
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("extra cache fields");
}
