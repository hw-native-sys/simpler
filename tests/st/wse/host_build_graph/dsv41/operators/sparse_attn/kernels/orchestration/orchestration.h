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
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

#include "orchestration_api.h"
#include <functional>
#include <optional>
#include "layout.h"

namespace dsv41::sparse_attn {
constexpr unsigned kernel_id(bool reuse) { return reuse ? 251 : 134; }

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using simpler::hbg::Tensor;

// ── Business Types ────────────────────

struct Lane {
    unsigned device, core, offset;
};
using LaneGroup = std::array<Lane, 5>;
using sparse_attn_layout::GroupTable;
using sparse_attn_layout::StatsTable;

enum class Source { Scan, Cpu, Resident, Roots };

struct FaRange {
    unsigned first, pages, end, lanes;
    Source source;
};

constexpr unsigned owner(unsigned b) { return 30 * (b / 20) + 3 * (b / 10 % 2) + b / 5 % 2 + 6 * (b % 5); }
constexpr unsigned RESULT_BYTES = 32 * 512 * 2;
constexpr unsigned weight_bytes(unsigned o) { return o % 3 == 2 ? 0 : 128; }
constexpr unsigned workspace_bytes(unsigned o) {
    return !weight_bytes(o) ? 0 : o % 30 < 6 ? sparse_attn_layout::OUTPUT : sparse_attn_layout::GATHERED_O;
}

struct FaInputs {
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> compact, window, meta, mask, headers, pages, records;
    std::array<Tensor, 16> result, positions;
    Tensor pool;
    std::array<Tensor, 80> length, swa_pos, request;
    bool external = false, remapped = false, resident_request = false;
    std::array<unsigned, 8> source_cores{};
    bool cpu = false, c1 = false, swa = false, draft = false, managed = false, direct = false, publish = true,
         roots = false, paged = false;
    std::array<unsigned, 8> counts{};
    unsigned lanes = 0, start = 0, publication = 2;
    bool reuse_attention = false;
    std::array<unsigned, 120> cores = [] {
        std::array<unsigned, 120> ids{};
        for (unsigned o = 0; o < 120; ++o)
            ids[o] = 36 * (o / 30) + o % 30;
        return ids;
    }();
};

inline std::array<unsigned, 80> compact_cores(const FaInputs &f) {
    std::array<unsigned, 80> result;
    for (unsigned b = 0; b < result.size(); ++b)
        result[b] = f.cores[owner(b)];
    return result;
}

inline void launch_fa(const Groups &graph, const FaInputs &f, std::optional<TaskId> query_publication);

// ── Business Orchestration ────────────

// Fixed BF16 compact queries arrive through K216's indirect delivery protocol.
// Standalone queries arrive with the request and managed queries carry their own producer.
inline void
orchestrate(const Groups &graph, const FaInputs &fields, std::optional<TaskId> query_publication = std::nullopt) {
    const bool indirect = !fields.direct && !fields.paged && fields.compact.front().dtype == DataType::BFLOAT16;
    if (indirect && !query_publication) throw std::invalid_argument("missing K216 query publication");
    launch_fa(graph, fields, indirect ? query_publication : std::nullopt);
}

// ── Field Decoding ────────────────────

// Decode only the two layer-specified spans. Scan headers arrive directly from the producer.
inline void decode_fields(FaInputs &f, const ChipTaskArgs &root, FaRange range) {
    const bool cpu = range.source == Source::Cpu;
    f.roots = range.source == Source::Roots;
    if (f.remapped && (range.source != Source::Scan || range.lanes != 1 || f.cores[0] != 143 || f.start != 1))
        throw std::invalid_argument("invalid FA relay placement");
    const unsigned prefix = 16 + 80 + 80 + 16 + (cpu ? 16 * range.lanes : 0);
    const unsigned readers_count = 8 * range.lanes;
    if ((!cpu && !f.roots && range.source != Source::Scan && range.source != Source::Resident) ||
        (range.lanes != 1 && range.lanes != 4) || range.first > range.pages || range.pages - range.first < prefix ||
        (range.source != Source::Resident && range.pages - range.first != prefix) || range.pages > range.end ||
        range.end > static_cast<unsigned>(root.tensor_count()) ||
        range.end - range.pages != readers_count + (f.roots                      ? 8 :
                                                    range.source == Source::Scan ? 0 :
                                                                                   readers_count))
        throw std::invalid_argument("invalid FA field range");

    f.cpu = cpu;
    f.lanes = range.lanes;
    unsigned cursor = range.first;
    auto take = [&](DataType type = DataType::UINT8) {
        const auto &field = root.tensor(cursor++).ref();
        if (field.dtype != type) throw std::invalid_argument("invalid FA field type");
        return field;
    };
    for (auto &v : f.result)
        v = take();
    if (cpu)
        for (unsigned b = 0; b < 80; ++b)
            if (b % 5 && b % 5 <= f.lanes) f.records[b] = take();
    for (auto &v : f.meta)
        v = take(f.remapped ? DataType::UINT8 : DataType::UINT64);
    for (auto &v : f.mask)
        v = take(f.remapped ? DataType::UINT8 : DataType::FLOAT32);
    for (auto &v : f.positions)
        v = take();
    // The layer owns any intervening roots. Page replicas follow token and lane order.
    cursor = range.pages;
    std::vector<unsigned> readers;
    for (unsigned t = 0; t < 8; ++t)
        for (unsigned l = 1; l <= f.lanes; ++l) {
            unsigned b = 10 * t + l;
            readers.push_back(b);
            f.pages[b] = take();
        }
    // Only headerless CPU segments use core order. Resident prefixes follow the page order.
    if (cpu)
        std::sort(readers.begin(), readers.end(), [](unsigned a, unsigned b) {
            return owner(a) < owner(b);
        });
    if (f.roots) {
        for (unsigned t = 0; t < 8; ++t)
            f.headers[10 * t] = take();
    } else if (range.source != Source::Scan)
        for (auto b : readers)
            f.headers[b] = take();
}

inline void decode_swa(FaInputs &f, const ChipTaskArgs &root, unsigned first, unsigned count) {
    if (count != 256 || uint64_t(first) + count > unsigned(root.tensor_count()))
        throw std::invalid_argument("invalid SWA fields");
    f.swa = true;
    for (auto &v : f.result)
        v = root.tensor(first++).ref();
    for (auto &v : f.meta)
        v = root.tensor(first++).ref();
    for (auto &v : f.mask)
        v = root.tensor(first++).ref();
    for (auto &v : f.swa_pos)
        v = root.tensor(first++).ref();
}

// The layer supplies the main pool and any cache-local page. L25 reads the latest scan headers.
inline void decode_c1(
    FaInputs &f, const ChipTaskArgs &root, unsigned first, unsigned count, unsigned start, Source source,
    bool borrowed = false
) {
    if (start > 131064 || uint64_t(first) + count > unsigned(root.tensor_count()) ||
        (source != Source::Cpu && source != Source::Scan && source != Source::Resident))
        throw std::invalid_argument("invalid C1 attention extent or source");
    f.c1 = true;
    f.start = start;
    f.cpu = source == Source::Cpu;
    f.lanes = std::min(4u, (start + 135) / 128);
    unsigned end = first + count;
    auto take = [&]() {
        if (first >= end) throw std::invalid_argument("short C1 attention column");
        return root.tensor(first++).ref();
    };
    auto active = [&](unsigned b) {
        return b % 5 && 128 * (b % 5 - 1) < start + b / 10 + 1;
    };
    for (auto &v : f.result)
        v = take();
    for (unsigned b = 0; b < 80; ++b)
        if (active(b)) f.records[b] = take();
    if (!f.cpu)
        for (unsigned b = 0; b < 80; ++b)
            if (active(b)) f.length[b] = take();
    for (auto &v : f.meta)
        v = take();
    for (unsigned b = 0; b < 80; ++b)
        if (f.cpu || !active(b)) f.mask[b] = take();
    for (auto &v : f.positions)
        v = take();
    std::vector<unsigned> readers;
    for (unsigned b = 0; b < 80; ++b)
        if (active(b) && b % 10 < 5) {
            if (!borrowed || b != 1) f.pages[b] = take();
            readers.push_back(b);
        }
    if (f.cpu) {
        std::sort(readers.begin(), readers.end(), [](unsigned a, unsigned b) {
            return owner(a) < owner(b);
        });
        for (auto b : readers)
            f.headers[b] = take();
    }
    if (first != end) throw std::invalid_argument("extra C1 attention fields");
}

constexpr unsigned segment_rows(unsigned first, unsigned selected) {
    return first < selected ? std::min(128u, selected - first) : 0;
}

template <class Row>
void bind_graph(FaInputs &f, const Row &row, const std::array<Tensor, 80> &scratch) {
    f.start = row.start;
    f.resident_request = true;
    f.managed = row.managed;
    f.swa = row.variant.swa();
    f.c1 = row.variant.c1();
    f.reuse_attention = row.variant.reuse_attention();
    f.lanes = f.swa ? 0 : std::min(4u, ((row.start + 8) / (f.c1 ? 1 : 2) + 127) / 128);
    for (unsigned b = 0; b < 80; ++b) {
        const unsigned o = owner(b), core = f.cores[o], l = b % 5;
        f.models[o] = row.model("fa", core);
        const auto &budget = scratch[b];
        unsigned end = 0;
        auto take = [&](unsigned size) {
            const auto begin = end;
            end += size;
            if (end > budget.nbytes()) throw std::invalid_argument("insufficient Attention lane budget");
            return budget.slice(0, begin, end);
        };
        f.workspace[o] = take(workspace_bytes(o));
        if (!l && !f.swa) f.positions[b / 5] = row("page_pos", core);
        if (f.swa) f.swa_pos[b] = row("swa_pos", core);
        const bool active = l && l <= f.lanes;
        if (f.c1 && active) {
            const unsigned rows = segment_rows(128 * (l - 1), std::min(512u, f.start + b / 10 + 1));
            f.records[b] = row.has("fa_records", core) ? row("fa_records", core) : take(320 * rows);
        }
        f.meta[b] = take(8 * sizeof(uint64_t));
        if (f.c1 && active) f.length[b] = row.has("fa_length", core) ? row("fa_length", core) : take(4);
        else f.mask[b] = take(sparse_attn_layout::MASK_BYTES);
        if (active && b % 10 < 5 && !(f.c1 && core == 6)) f.pages[b] = row(f.c1 ? "FA.pages.C1" : "FA.pages.C2", core);
    }
}

inline uint64_t address(const Tensor &v);
inline uint32_t local_offset(unsigned, const Tensor &, uint64_t, DataType, unsigned);
inline void decode_direct(FaInputs &f, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar) {
    if (uint64_t(tensor) + 496 > unsigned(root.tensor_count()) || uint64_t(scalar) + 11 > unsigned(root.scalar_count()))
        throw std::invalid_argument("short direct FA fields");
    f.direct = f.swa = true;
    f.publish = false;
    f.publication = root.scalar<uint64_t>(scalar++);
    for (unsigned b = 0; b < 80; ++b) {
        const auto o = owner(b);
        f.cores[o] = (root.scalar<uint64_t>(scalar + b / 8) >> (8 * (b % 8))) & 255;
        if (f.cores[o] >= 144) throw std::invalid_argument("invalid FA core");
        f.workspace[o] = root.tensor(tensor++).ref();
        f.models[o] = root.tensor(tensor++).ref();
        f.compact[b] = root.tensor(tensor++).ref();
        f.meta[b] = root.tensor(tensor++).ref();
        f.mask[b] = root.tensor(tensor++).ref();
        f.swa_pos[b] = root.tensor(tensor++).ref();
        if (tensor > unsigned(root.tensor_count())) throw std::invalid_argument("short direct FA input");
        const auto &meta = f.meta[b];
        local_offset(f.cores[o], meta, 64, DataType::UINT64, 8);
        if (!reinterpret_cast<const uint64_t *>(address(meta))[3]) f.window[b] = root.tensor(tensor++).ref();
        if (b % 5 == 0) f.result[b / 5] = root.tensor(tensor++).ref();
    }
    scalar += 10;
}

inline void decode_paged(
    FaInputs &f, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar, bool scan, bool external = false
) {
    f.external = external;
    f.paged = true;
    f.cpu = !scan;
    f.c1 = true;
    f.publish = false;
    f.publication = root.scalar<uint64_t>(scalar++);
    f.pool = root.tensor(tensor++).ref();
    for (unsigned t = 0; t < 8; ++t) {
        auto n = root.scalar<uint64_t>(scalar + 10 + t);
        if (n > 512) throw std::invalid_argument("invalid attention segment count");
        f.counts[t] = n;
        f.lanes = std::max(f.lanes, unsigned(n + 127) / 128);
    }
    for (unsigned b = 0; b < 80; ++b) {
        const auto o = owner(b), l = b % 5;
        f.cores[o] = (root.scalar<uint64_t>(scalar + b / 8) >> (8 * (b % 8))) & 255;
        if (f.cores[o] >= 144) throw std::invalid_argument("invalid FA core");
        bool active = l && 128 * (l - 1) < f.counts[b / 10];
        f.workspace[o] = root.tensor(tensor++).ref();
        f.models[o] = root.tensor(tensor++).ref();
        f.compact[b] = root.tensor(tensor++).ref();
        f.meta[b] = root.tensor(tensor++).ref();
        (scan && active ? f.length[b] : f.mask[b]) = root.tensor(tensor++).ref();
        if (!l) {
            f.window[b] = root.tensor(tensor++).ref();
            f.positions[b / 5] = root.tensor(tensor++).ref();
            f.result[b / 5] = root.tensor(tensor++).ref();
        } else if (active) {
            f.records[b] = root.tensor(tensor++).ref();
            if (b % 10 < 5) {
                f.pages[b] = root.tensor(tensor++).ref();
                if (external) {
                    if (l == 1) f.headers[10 * (b / 10)] = root.tensor(tensor++).ref();
                } else if (!scan) f.headers[b] = root.tensor(tensor++).ref();
            }
        }
    }
    scalar += 18;
    if (external) {
        const auto word = root.scalar<uint64_t>(scalar++);
        for (unsigned t = 0; t < 8; ++t)
            f.source_cores[t] = (word >> (8 * t)) & 255;
    }
}

// ── Leaf Tasks ────────────────────────

inline void prepare_group(const LaneGroup &lanes, const std::array<StatsTable *, 5> &tables, unsigned root);
inline uint64_t address(const Tensor &v);
inline uint32_t
local_offset(unsigned b, const Tensor &v, uint64_t bytes, DataType type = DataType::UINT8, unsigned align = 4);

// The first head keeps its K216 and K221 producers on core 0 when its reduction root moves to 143.
// The window DMA reads exactly the distinct physical rows in first-use order.
inline void bind_relay(
    const FaInputs &f, unsigned device, const std::array<uint32_t, 80> &offsets, CoreTaskArgs &sender,
    std::array<Tensor, 9> &pieces, WseLaunchSpec &launch
) {
    using namespace sparse_attn_layout;
    const auto &query = f.compact[0], &window = f.window[0];
    const auto q = local_offset(0, query, 32768, DataType::UINT8, 64);
    const auto w = local_offset(0, window, 256 * 544);
    const auto *pos = reinterpret_cast<const int32_t *>(address(f.positions[0]));
    const auto *meta = reinterpret_cast<const uint64_t *>(address(f.meta[0]));
    std::vector<unsigned> unique;
    for (unsigned i = 0; i < 128; ++i) {
        if (pos[i] < -1 || pos[i] >= 256) throw std::invalid_argument("invalid remote window position");
        if (pos[i] >= 0 && std::find(unique.begin(), unique.end(), unsigned(pos[i])) == unique.end())
            unique.push_back(pos[i]);
    }
    if (unique.size() != meta[7] || unique.size() > 2) throw std::invalid_argument("wrong remote window row count");
    const uint32_t notify = offsets[0] + DELIVERY_EXT_NOTIFY;
    if (notify >= (1u << 27)) throw std::invalid_argument("invalid relay notification");
    std::vector<wse::AllToAllVSend> sends;
    sends.push_back({1, q, uint32_t(offsets[0] + QUERY), 32768, notify});
    for (unsigned i = 0; i < unique.size(); ++i) {
        if (i && unique[i] == unique[i - 1] + 1) sends.back().bytes += 544;
        else sends.push_back({1, w + 544 * unique[i], uint32_t(offsets[0] + PARTIAL_O + 544 * i), 544, notify});
    }
    // Partition only the actual read union. Each disjoint window interval occupies one input.
    const unsigned parts = 10 - sends.size();
    for (unsigned i = 0; i < parts; ++i)
        pieces[i] = query.slice(0, 64 * (512 * i / parts), 64 * (512 * (i + 1) / parts));
    for (unsigned i = 1; i < sends.size(); ++i) {
        const auto off = sends[i].src_offset - w;
        pieces[parts + i - 1] = window.slice(0, off / 544, (off + sends[i].bytes) / 544);
    }
    for (auto &piece : pieces) {
        sender.add_input(piece);
    }
    sender.add_scalar(0ull, 0ull, 34ull | (uint64_t(sends.size()) << 8) | (uint64_t(device) << 32));
    for (unsigned i = 0; i < MAX_EXT_SENDS_PER_CORE; ++i) {
        if (i >= sends.size()) {
            sender.add_scalar(0ull, 0ull);
            continue;
        }
        const auto &s = sends[i];
        sender.add_scalar(
            uint64_t(s.src_offset) | (uint64_t(s.dst_offset) << 32),
            uint64_t(s.bytes) | (uint64_t(notify) << 24) | (143ull << 51)
        );
    }
    launch.placement.emplace_back(0u);
    launch.block_args.push_back(&sender);
    auto *base = reinterpret_cast<uint8_t *>(address(f.workspace[0]));
    auto *receiver = reinterpret_cast<ExtRecvTable *>(base + DELIVERY_EXT_INFO);
    receiver->count = 1;
    receiver->device = device;
    receiver->local_core = 143;
    receiver->entries[0] = {0u, uint32_t(32768 + 544 * unique.size()), notify};

    // Expand four parts in place, then fan each part out in destination lane order.
    auto *plan = base + DELIVERY + 64 + sizeof(wse::CollectiveGroup<80>);
    const unsigned count = 16;
    std::memcpy(plan, &count, 4);
    for (unsigned lane = 1; lane < 5; ++lane) {
        auto *dst = reinterpret_cast<uint8_t *>(address(f.workspace[owner(lane)]));
        const uint32_t counter = offsets[lane] + DELIVERY;
        const wse::AllToAllVReceive recv{counter, 32768};
        std::memcpy(dst + DELIVERY + 64 + sizeof(wse::CollectiveGroup<80>) + 4, &recv, sizeof(recv));
        for (unsigned part = 0; part < 4; ++part) {
            const uint32_t off = QUERY + part * 16384;
            const wse::AllToAllVSend send{lane, offsets[0] + off, offsets[lane] + off, 8192, counter};
            std::memcpy(plan + 12 + ((lane - 1) * 4 + part) * sizeof(send), &send, sizeof(send));
        }
    }
}

// The current Window can have holes anywhere in its supplied positions.
inline void prepare_mask(const FaInputs &f, unsigned b, unsigned n) {
    const int32_t *positions = nullptr;
    if (f.swa || b % 5 == 0) {
        const auto &view = f.swa ? f.swa_pos[b] : f.positions[b / 5];
        local_offset(f.cores[owner(b)], view, 4 * n, f.swa ? DataType::INT32 : DataType::UINT8);
        positions = reinterpret_cast<const int32_t *>(address(view));
    }
    auto *mask = reinterpret_cast<float *>(address(f.mask[b]));
    for (unsigned i = 0; i < 128; ++i) {
        const int32_t pos = positions && i < n ? positions[i] : -1;
        if (pos < -1 || pos >= 256) throw std::invalid_argument("invalid Attention window position");
        mask[i] = i < n && (!positions || pos >= 0) ? 0.0f : -std::numeric_limits<float>::infinity();
    }
}

inline void launch_fa(const Groups &graph, const FaInputs &f, std::optional<TaskId> query_publication) {
    using namespace sparse_attn_layout;
    const auto device = rt_wse_device_id();
    const unsigned publication = f.publication, pair_base = 16;
    const bool dynamic = f.c1 && !f.cpu;
    const bool separate = f.c1 || f.cpu;
    if (!f.swa &&
        (f.pool.dtype != DataType::UINT8 || !f.pool.is_contiguous || !f.pool.nbytes() || f.pool.nbytes() % 320))
        throw std::invalid_argument("invalid FA pool");
    std::vector<CoreTaskArgs> blocks(f.external ? 88 : f.remapped ? 81 : 80);
    std::vector<std::array<Tensor, 9>> views(blocks.size());
    std::vector<wse::GroupEndpoint> members;
    std::array<std::vector<wse::GroupEndpoint>, 16> heads;
    std::array<std::vector<wse::GroupEndpoint>, 8> pairs;
    std::array<StatsTable *, 80> tables{};
    std::array<uint32_t, 80> offsets{}, records{};
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (f.publish) launch.group_ids.push_back(publication);
    wse::CollectiveGroup<80> group{};
    for (unsigned b = 0; b < 80; ++b)
        group.members[b] = {device, f.cores[owner(b)]};

    // Each token has two five-lane halves. Only active compressed lanes of the first half read GM.
    for (unsigned b = 0; b < 80; ++b) {
        const unsigned o = owner(b), core = f.cores[o], head = b / 5, t = b / 10, l = b % 5;
        const bool active = l && (f.paged ? 128 * (l - 1) < f.counts[t] : l <= f.lanes),
                   reader = active && head % 2 == 0;
        const auto &ws = f.workspace[o], &sink = f.models[o];
        offsets[b] = local_offset(core, ws, workspace_bytes(o), DataType::UINT8, 64);
        local_offset(core, sink, SINK_BYTES);
        const bool relay = f.remapped && b == 0;
        const auto &query = f.compact[b];
        if (f.managed) {
            if (query.dtype != DataType::UINT8 || query.nbytes() != 32768 || !query.is_contiguous || query.manual_dep ||
                query.start_offset || query.buffer.size != 32768)
                throw std::invalid_argument("invalid managed K216 root");
        } else if (f.remapped) local_offset(relay ? 0 : core, query, 32768, DataType::UINT8, 64);
        else
            local_offset(
                core, query, (f.direct || f.paged) ? 65536 : 32768, f.external ? DataType::UINT8 : DataType::BFLOAT16
            );
        const auto &metadata = f.draft ? f.request[b] : f.meta[b];
        const auto &mask = dynamic && active ? f.length[b] : f.mask[b];
        const unsigned first = l ? 128 * (l - 1) : 0;
        const unsigned limit = f.c1         ? f.start + t + 1 :
                               f.start      ? (f.start + t + 1) / 2 :
                               f.lanes == 1 ? 1 + t / 2 :
                                              65532 + (t + 1) / 2;
        const unsigned selected = f.paged ? f.counts[t] : std::min(512u, limit);
        const unsigned n = f.swa ? (l < 3 ? 26 : 25) : l ? segment_rows(first, selected) : 128;
        if (f.draft) local_offset(core, metadata, 576 + 4 * n, DataType::UINT8, 8);
        else {
            const bool bytes = f.resident_request || f.external || f.remapped;
            local_offset(core, metadata, 64, bytes ? DataType::UINT8 : DataType::UINT64, 8);
            if (mask.dtype != DataType::UINT8 && (dynamic || mask.dtype != DataType::FLOAT32))
                throw std::invalid_argument("invalid FA mask encoding");
            local_offset(core, mask, dynamic && active ? 4 : 512, mask.dtype);
        }
        const auto *meta = reinterpret_cast<const uint64_t *>(address(metadata));
        const uint64_t role = f.swa ? 0 :
                                      (t % 2) | ((head % 2) << 1) | (unsigned(reader) << 2) | (unsigned(relay) << 6) |
                                          (unsigned(!f.external && (separate || reader)) << 7) | (first << 8) |
                                          (uint64_t(separate ? selected : limit) << 18);
        if (f.resident_request) {
            const uint64_t words[8] = {
                1,
                1,
                f.swa ? 0u :
                f.c1  ? 1u :
                        2u,
                reader ? (limit + 127) / 128 : 0u,
                f.swa ? 0u : f.pool.nbytes() / 320,
                n,
                role,
                dynamic ? 2u : 0u
            };
            std::memcpy(reinterpret_cast<void *>(address(metadata)), words, sizeof(words));
            if (!dynamic || !active) prepare_mask(f, b, n);
        } else if (f.direct) {
            if (meta[0] || meta[1] || meta[2] || meta[3] > 1 || meta[5] != (meta[4] ? 128 : n) ||
                meta[6] != unsigned(l && meta[4]) || meta[7])
                throw std::invalid_argument("invalid local attention metadata");
        } else if (meta[0] != unsigned(!f.paged) || meta[1] != unsigned(!f.paged) ||
                   meta[2] != (f.swa    ? 0 :
                               separate ? 1 :
                                          2) ||
                   meta[4] != (f.swa ? 0 : f.pool.nbytes() / 320) || meta[5] != n || meta[6] != role ||
                   (relay ? meta[7] > 2 :
                            meta[7] != (dynamic    ? 2u :
                                        f.external ? 1u :
                                                     0u)) ||
                   (!reader && meta[3]))
            throw std::invalid_argument("invalid FA role or main pool");

        // Reset per-request notifications and the delivery plan before exposing any table to K134.
        auto *base = reinterpret_cast<uint8_t *>(address(ws));
        std::memset(base + COMM_ACK, 0, STATS_TABLE - COMM_ACK);
        tables[b] = reinterpret_cast<StatsTable *>(base + STATS_TABLE);
        std::memset(base + DELIVERY, 0, DELIVERY_BYTES);
        group.local_rank = b;
        auto *plan = base + DELIVERY + 64;
        std::memcpy(plan, &group, sizeof(group));
        const wse::AllToAllVReceive receive{offsets[b] + uint32_t(DELIVERY), 0};
        std::memcpy(plan + sizeof(group) + 4, &receive, sizeof(receive));
        for (unsigned pe = 0; pe < 4; ++pe) {
            wse::GroupEndpoint ep{device, core, pe};
            members.push_back(ep);
            heads[head].push_back(ep);
            if (active) pairs[t].push_back(ep);
        }

        // Slots 4–7 are U8 on every core. Non-readers load eight FP32 sink values per PE on this core.
        auto &v = views[b];
        v[1] = f.compact[b];
        v[2] = f.draft ? metadata.slice(0, 0, 64) : metadata;
        v[3] = f.draft ? metadata.slice(0, 64, 576) : mask;
        v[4] = sink;
        if (f.swa) {
            if (f.direct && meta[3]) {
                auto *values = reinterpret_cast<const float *>(address(mask));
                if (std::any_of(values, values + 128, [](float v) {
                        return v == 0;
                    }))
                    throw std::invalid_argument("empty pool has active rows");
            } else local_offset(core, f.window[b], f.direct ? f.window[b].nbytes() : 256 * 544);
            v[5] = f.window[b];
            if (f.direct && meta[3]) {
                v[4] = sink.slice(0, 0, 64);
                v[5] = sink.slice(0, 64, l ? 96 : 128);
            }
            v[6] = f.draft ? metadata.slice(0, 576, 576 + 4 * n) : f.swa_pos[b];
            local_offset(core, v[6], 4 * meta[5], f.draft ? DataType::UINT8 : DataType::INT32);
            if (l) {
                v[4] = sink.slice(0, 0, 64);
                v[7] = sink.slice(0, f.direct && meta[3] ? 96 : 64, 128);
            } else {
                local_offset(core, f.result[head], RESULT_BYTES);
                v[7] = f.result[head];
            }
        } else if (relay) {
            local_offset(core, f.positions[head], 512);
            local_offset(core, f.result[head], RESULT_BYTES);
            v[1] = sink.slice(0, 0, 32);
            v[4] = sink.slice(0, 32, 64);
            v[5] = sink.slice(0, 64, 128);
            v[6] = f.positions[head];
            v[7] = f.result[head];
        } else if (!l) {
            local_offset(core, f.window[b], f.paged ? f.window[b].nbytes() : 256 * 544);
            local_offset(core, f.positions[head], 512);
            local_offset(core, f.result[head], RESULT_BYTES);
            v[5] = f.window[b];
            v[6] = f.positions[head];
            v[7] = f.result[head];
        } else if (reader && (f.roots || f.external)) {
            if (f.external ? (!meta[3] || meta[3] > 1024) : meta[3] != (limit + 127) / 128)
                throw std::invalid_argument("invalid root-backed FA pages");
            local_offset(core, f.pages[b], 4 * meta[3]);
            v[4] = sink.slice(0, 0, 64);
            v[5] = f.pool;
            v[6] = sink.slice(0, 64, 128);
            v[7] = f.pages[b];
        } else if (reader) {
            const unsigned bytes = 4 * (f.cpu ? n : 1 + selected);
            const auto &ids = f.headers[b];
            if (ids.nbytes() != bytes && (f.cpu || ids.nbytes() != 2052))
                throw std::invalid_argument("invalid FA selection extent");
            if (!meta[3] || meta[3] > (f.c1 ? 1024 : 512) || (!f.cpu && meta[3] != (limit + 127) / 128))
                throw std::invalid_argument("invalid FA pages");
            local_offset(core, ids, ids.nbytes());
            local_offset(core, f.pages[b], 4 * meta[3]);
            v[5] = f.pool;
            v[6] = ids.slice(0, 0, bytes);
            v[7] = f.pages[b];
        } else if (dynamic && active) {
            local_offset(core, f.headers[b], 2052);
            v[6] = f.headers[b].slice(0, 0, 4);
            v[4] = sink.slice(0, 0, 64);
            v[5] = sink.slice(0, 64, 96);
            v[7] = sink.slice(0, 96, 128);
        } else {
            for (unsigned pe = 0; pe < 4; ++pe)
                v[4 + pe] = sink.slice(0, 32 * pe, 32 * (pe + 1));
        }

        // CPU records have their own output. Other blocks split the workspace at the partial rows.
        const bool sender = f.roots && b % 10 == 0;
        if (sender) {
            v[0] = ws;
            v[8] = f.headers[b].slice(0, 0, 4 * (1 + selected));
            local_offset(core, f.headers[b], 2052);
        } else if (separate && active) {
            v[0] = ws;
            v[8] = f.records[b];
            records[b] = local_offset(core, v[8], 320 * n);
        } else {
            v[0] = ws.slice(0, 0, PARTIAL_O);
            v[8] = ws.slice(0, PARTIAL_O, workspace_bytes(o));
            records[b] = offsets[b] + PARTIAL_O;
        }
        auto &block = blocks[b];
        block.add_inout(v[0]);
        for (unsigned i = 1; i < 7; ++i) {
            if (dynamic && active && i == 3) block.add_output(v[i]);
            else block.add_input(v[i]);
        }
        if (l) block.add_input(v[7]);
        else block.add_output(v[7]);
        if (sender) block.add_input(v[8]);
        else if (separate && active) block.add_output(v[8]);
        else block.add_inout(v[8]);
        block.add_scalar(
            uint64_t(HEAD_GROUP_BASE + head),
            uint64_t((f.publish ? publication : HEAD_GROUP_BASE + head) | ((pair_base + t) << 8)),
            (relay ? 4ull : 1ull) |
                (f.roots    ? 8ull :
                 f.external ? 16ull :
                              0ull) |
                (uint64_t(core) << 16) | (uint64_t(device) << 32)
        );
        for (unsigned i = 0; i < 12; ++i)
            block.add_scalar(0ull);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    if (f.remapped) bind_relay(f, device, offsets, blocks[80], views[80], launch);

    // Each external core supplies the Count and eight disjoint live ID slices. In token order,
    // the first lane receives Count with its IDs and every later lane receives only its own IDs.
    if (f.external) {
        std::map<unsigned, unsigned> senders;
        for (unsigned t = 0; t < 8; ++t) {
            const unsigned core = f.source_cores[t];
            if (core >= 144 || f.counts[t] < 8 || !senders.emplace(core, t).second)
                throw std::invalid_argument("invalid external attention root");
            for (unsigned b = 0; b < 80; ++b)
                if (f.cores[owner(b)] == core) throw std::invalid_argument("attention sender aliases a reader");
        }
        unsigned index = 80;
        for (auto [core, t] : senders) {
            auto &block = blocks[index];
            auto &pieces = views[index++];
            const auto &root = f.headers[10 * t];
            const auto src = local_offset(core, root, 2052);
            pieces[0] = root.slice(0, 0, 4);
            for (unsigned i = 0; i < 8; ++i) {
                auto begin = 4 * (1 + i * f.counts[t] / 8), end = 4 * (1 + (i + 1) * f.counts[t] / 8);
                pieces[1 + i] = root.slice(0, begin, end);
            }
            for (auto &v : pieces)
                block.add_input(v);
            const unsigned sends = (f.counts[t] + 127) / 128;
            block.add_scalar(
                0ull, 0ull, 2ull | (uint64_t(sends) << 8) | (uint64_t(core) << 16) | (uint64_t(device) << 32)
            );
            for (unsigned i = 0; i < MAX_EXT_SENDS_PER_CORE; ++i) {
                if (i >= sends) {
                    block.add_scalar(0ull, 0ull);
                    continue;
                }
                const unsigned b = t * 10 + 1 + i, dst = f.cores[owner(b)];
                const auto n = std::min(128u, f.counts[t] - 128 * i);
                const uint32_t bytes = 4 * (n + unsigned(!i)), start = src + (i ? 4 * (128 * i + 1) : 0);
                const uint32_t landing = offsets[b] + PARTIAL_O, notify = offsets[b] + DELIVERY_EXT_NOTIFY;
                if (notify >= (1u << 27)) throw std::invalid_argument("FA notification offset overflow");
                auto *table = reinterpret_cast<ExtRecvTable *>(address(f.workspace[owner(b)]) + DELIVERY_EXT_INFO);
                table->count = 1;
                table->device = device;
                table->local_core = dst;
                table->entries[0] = {core, bytes, notify};
                block.add_scalar(
                    uint64_t(start) | (uint64_t(landing) << 32),
                    uint64_t(bytes) | (uint64_t(notify) << 24) | (uint64_t(dst) << 51)
                );
            }
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }
    // Across batches only the eight roots survive. Deliver each segment before the pair barrier.
    if (f.roots)
        for (unsigned t = 0; t < 8; ++t) {
            const unsigned a = 10 * t;
            const auto src = local_offset(f.cores[owner(a)], views[a][8], views[a][8].nbytes());
            auto *plan = reinterpret_cast<uint8_t *>(address(f.workspace[owner(a)])) + DELIVERY + 64 + sizeof(group);
            std::memcpy(plan, &f.lanes, 4);
            for (unsigned l = 1; l <= f.lanes; ++l) {
                const unsigned b = a + l;
                const auto *meta = reinterpret_cast<const uint64_t *>(address(f.meta[b]));
                const unsigned bytes = 4 * (unsigned(meta[5]) + (l == 1));
                const unsigned off = l == 1 ? 0 : 4 * (1 + 128 * (l - 1));
                if (off + bytes > views[a][8].nbytes()) throw std::invalid_argument("short resident FA root");
                const uint32_t notify = offsets[b] + DELIVERY;
                const wse::AllToAllVSend send{
                    b, src + off, uint32_t(offsets[b] + PARTIAL_O + 128 * 320), bytes, notify
                };
                std::memcpy(plan + 12 + (l - 1) * sizeof(send), &send, sizeof(send));
                auto *dst =
                    reinterpret_cast<uint8_t *>(address(f.workspace[owner(b)])) + DELIVERY + 64 + sizeof(group) + 4;
                const wse::AllToAllVReceive recv{notify, bytes};
                std::memcpy(dst, &recv, sizeof(recv));
            }
        }
    // The window lane is the root. Empty lanes participate in reduction and publication.
    for (unsigned h = 0; h < 16; ++h) {
        LaneGroup lanes{};
        std::array<StatsTable *, 5> stats{};
        for (unsigned l = 0; l < 5; ++l) {
            const unsigned b = 5 * h + l;
            lanes[l] = {device, f.cores[owner(b)], offsets[b]};
            stats[l] = tables[b];
        }
        prepare_group(lanes, stats, 0);
    }

    // PE0 sends 320 bytes per selected row to the matching second-half lane between pair barriers.
    for (unsigned t = 0; t < 8; ++t)
        for (unsigned l = 1; l <= f.lanes; ++l) {
            if (f.paged && 128 * (l - 1) >= f.counts[t]) continue;
            const unsigned a = t * 10 + l, b = a + 5;
            const uint32_t notify = offsets[b] + COMM_NOTIFY;
            auto &src = tables[a]->pair, &dst = tables[b]->pair;
            src.group = {0u, {{group.members[a], group.members[b]}}};
            dst.group = src.group;
            dst.group.local_rank = 1;
            src.send = {1, records[a], records[b], 0, notify};
            dst.send = {};
            src.notify_offset = dst.notify_offset = notify;
        }

    // Register publication, head and pair groups in order. All 80 blocks reach publication before K26.
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    if (f.publish) graph(publication, members, true);
    for (unsigned h = 0; h < 16; ++h) {
        launch.group_ids.push_back(HEAD_GROUP_BASE + h);
        graph(HEAD_GROUP_BASE + h, heads[h], false);
    }
    for (unsigned t = 0; t < 8 && !f.swa; ++t) {
        if (pairs[t].empty()) continue;
        launch.group_ids.push_back(pair_base + t);
        graph(pair_base + t, pairs[t], true);
    }
    if (query_publication) invocation.set_dependencies(&*query_publication, 1);
    rt_submit_wse_task(kernel_id(f.reuse_attention), invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K134 submission failed");
}

inline uint64_t address(const Tensor &v) { return v.buffer.addr + v.start_offset * get_element_size(v.dtype); }
inline uint32_t local_offset(unsigned b, const Tensor &v, uint64_t bytes, DataType type, unsigned align) {
    const auto win = rt_wse_local_sram(b);
    if (!v.is_contiguous || v.dtype != type || v.nbytes() != bytes)
        throw std::invalid_argument("invalid FA field extent or encoding");
    auto a = address(v);
    if (a < win.base || bytes > win.bytes || a - win.base > win.bytes - bytes || a % align || (a - win.base) % align)
        throw std::invalid_argument("invalid FA local span");
    return a - win.base;
}

template <class BufferFn>
inline void write_lane_table(const LaneGroup &places, const std::array<GroupTable<5> *, 5> &dests, BufferFn buffer_at) {
    wse::CollectiveGroup<5> group{};
    std::array<wse::CollectiveBuffer, 5> bufs{};
    for (size_t r = 0; r < 5; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(static_cast<uint32_t>(r), places[r].offset);
        const auto win = rt_wse_local_sram(places[r].core);
        if (!wse::detail::valid_buffers(bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Attention collective buffer");
    }
    for (size_t r = 0; r < 5; ++r) {
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        dests[r]->group = group;
        dests[r]->buffers = bufs;
    }
}

inline void prepare_group(const LaneGroup &lanes, const std::array<StatsTable *, 5> &tables, unsigned root) {
    using namespace sparse_attn_layout;
    if (root >= lanes.size()) throw std::invalid_argument("invalid attention output lane");
    LaneGroup ordered{};
    std::array<uint32_t, 5> rank{};
    for (unsigned i = 0; i < lanes.size(); ++i) {
        rank[i] = i == root ? 0 : (i < root ? i + 1 : i);
        ordered[rank[i]] = lanes[i];
    }
    for (auto *table : tables)
        if (table) table->gathered_rank = rank;
    auto build = [&](bool root_first, auto field_ptr, auto buffers) {
        std::array<GroupTable<5> *, 5> dests{};
        for (unsigned i = 0; i < tables.size(); ++i)
            if (tables[i]) dests[root_first ? rank[i] : i] = &(tables[i]->*field_ptr);
        write_lane_table(root_first ? ordered : lanes, dests, buffers);
    };

    // Statistics and synchronization use lane order. Release and gathers use root-first order.
    build(false, &StatsTable::lanes, [](uint32_t r, uint32_t b) {
        const auto req = wse::allgather_requirements(5, r, 128);
        return wse::CollectiveBuffer{
            b + uint32_t(STAT_SRC), 128, b + uint32_t(ALL_STATS), 640, 0, 0, b + uint32_t(MAX_NOTIFY),
            req.counter_count
        };
    });
    build(false, &StatsTable::sync, [](uint32_t r, uint32_t b) {
        const auto req = wse::allgather_requirements(5, r, 4);
        return wse::CollectiveBuffer{
            b + uint32_t(COMM_ACK), 4, b + uint32_t(COMM_ACK) + 8, 20, 0, 0, b + uint32_t(SYNC_NOTIFY),
            req.counter_count
        };
    });
    build(true, &StatsTable::release, [](uint32_t r, uint32_t b) {
        const auto req = wse::broadcast_requirements(5, r, 4);
        return wse::CollectiveBuffer{
            r ? 0u : b + uint32_t(COMM_ACK),
            r ? 0u : 4u,
            b + uint32_t(COMM_ACK) + 4,
            4,
            0,
            0,
            req.counter_count ? b + uint32_t(RELEASE_NOTIFY) : 0u,
            req.counter_count
        };
    });
    auto gather = [&](auto dest_fn, uint32_t src, uint32_t dst, uint32_t bytes, uint32_t relay, uint32_t notify) {
        std::array<GroupTable<5> *, 5> dests{};
        for (unsigned i = 0; i < tables.size(); ++i)
            if (tables[i]) dests[rank[i]] = dest_fn(tables[i]);
        write_lane_table(ordered, dests, [=](uint32_t r, uint32_t b) {
            const auto req = wse::gather_requirements(5, r, bytes);
            return wse::CollectiveBuffer{
                b + src,
                bytes,
                r ? 0u : b + dst,
                r ? 0u : 5 * bytes,
                req.scratch_bytes ? b + relay : 0u,
                req.scratch_bytes,
                req.counter_count ? b + notify : 0u,
                req.counter_count
            };
        });
    };
    gather(
        [](StatsTable *t) {
            return &t->mass;
        },
        STAT_SRC, STAT_SCRATCH, 128, STAT_SCRATCH, MASS_NOTIFY
    );

    // Each gather reuses the landing area after the four root PEs finish reading the previous round.
    for (unsigned round = 0; round < 8; ++round) {
        const unsigned row = 16 * (round / 2) + 4 * (round % 2);
        gather(
            [round](StatsTable *t) {
                return &t->output[round];
            },
            PARTIAL_O + row * ROW_BYTES, GATHERED_O, ROUND_BYTES, RELAY_O, OUTPUT_NOTIFY
        );
    }
}

}  // namespace dsv41::sparse_attn
