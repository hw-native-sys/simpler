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

#include "orchestration_api.h"
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <vector>

namespace dsv41::c1 {

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

struct History {
    const Tensor &pool, &main_pages;
    const std::array<Tensor, 8> &split_k, &split_s, &split_pages;
    const std::array<Tensor, 120> &candidate;

    Tensor pages(unsigned start) const { return main_pages.slice(0, 0, 4 * ((start + 128) / 128)); }
};

// The group history belongs to one entry. Ordered and canonical memberships remain distinct.
inline void define_group(
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> &groups, uint32_t id, std::vector<wse::GroupEndpoint> members,
    bool canonical
) {
    auto key = [](const auto &e) {
        return std::make_tuple(e.device_id, e.core_id, e.pe_id);
    };
    if (canonical)
        std::sort(members.begin(), members.end(), [&](const auto &a, const auto &b) {
            return key(a) < key(b);
        });
    const auto prior = groups.find(id);
    if (prior != groups.end() && std::equal(
                                     members.begin(), members.end(), prior->second.begin(), prior->second.end(),
                                     [&](const auto &a, const auto &b) {
                                         return key(a) == key(b);
                                     }
                                 ))
        return;
    rt_define_wse_domain_group(id, members);
    if (rt_is_fatal()) throw std::runtime_error("C1 group declaration failed");
    groups[id] = std::move(members);
}

inline constexpr unsigned Workspace = 80, Pool = 360, OutputChain = 801, Models = 1521, Experts = 1641, Index = 1771;

inline unsigned context(const ChipTaskArgs &root, bool indexed = false) {
    if (root.has_error() || root.scalar_count() > (indexed ? 1 : 0) || root.tensor_count() <= int(Pool))
        throw std::invalid_argument("invalid standalone C1 entry");
    const auto &home = root.tensor(Pool).ref();
    if (home.dtype != DataType::UINT8 || home.ndims != 2 || home.shapes[1] != 320 ||
        (home.shapes[0] != 256 && home.shapes[0] != 131072) || home.strides[0] != 320 || home.strides[1] != 1)
        throw std::invalid_argument("invalid C1 compressed pool");
    return home.shapes[0] == 256 ? 8 : 131064;
}

inline unsigned transform_mode(const ChipTaskArgs &root) {
    if (!root.scalar_count()) return 0;
    const auto mode = root.scalar<uint64_t>(0);
    if (mode != 1 && mode != 2) throw std::invalid_argument("invalid C1 Hadamard mode");
    return static_cast<unsigned>(mode);
}

class CoreSegments {
public:
    CoreSegments(const Tensor &root, unsigned core) :
        root_(root) {
        const auto window = rt_wse_local_sram(core);
        const auto address = root.buffer.addr + root.start_offset;
        if (root.dtype != DataType::UINT8 || root.ndims != 1 || root.strides[0] != 1 || address < window.base ||
            address - window.base > window.bytes || root.nbytes() > window.bytes - (address - window.base) ||
            (address - window.base) % 128 != 0)
            throw std::invalid_argument("invalid C1 local column");
    }

    void take(Tensor &view, uint64_t length) {
        if (!length) return;
        const uint64_t start = (end_ + 127) & ~uint64_t{127};
        if (start > root_.nbytes() || length > root_.nbytes() - start)
            throw std::invalid_argument("C1 segment exceeds its local allocation");
        end_ = start + length;
        view = root_.slice(0, start, end_);
    }

    void finish() const {
        if (end_ != root_.nbytes()) throw std::invalid_argument("unused bytes in C1 local column");
    }

private:
    const Tensor &root_;
    uint64_t end_ = 0;
};

struct StageBudget {
    unsigned layer;
    const char *stage;
    unsigned core;
    bool weight;
    unsigned size;
};

// Keep per-core slicing independent of the calling graph's row representation.
using StageColumns = std::map<std::pair<bool, unsigned>, Tensor>;
template <size_t N, class Bind>
void partition_columns(const StageColumns &parents, const StageBudget (&budgets)[N], Bind bind) {
    std::map<StageColumns::key_type, CoreSegments> columns;
    for (const auto &[key, parent] : parents)
        columns.try_emplace(key, parent, key.second);
    for (const auto &s : budgets) {
        if (!s.size) throw std::invalid_argument("invalid stage budget");
        Tensor view;
        columns.at({s.weight, s.core}).take(view, s.size);
        if (std::string_view(s.stage) == "combine" &&
            view.buffer.addr + view.start_offset - rt_wse_local_sram(s.core).base + view.nbytes() > (1u << 27))
            throw std::invalid_argument("Combine notification exceeds 27 bits");
        bind(s, view);
    }
    for (const auto &[key, column] : columns)
        column.finish();
}
}  // namespace dsv41::c1

namespace dsv41::c1_full {
struct Signature {
    unsigned start, split, attention, scan, tensors;
    unsigned transform = 0, matrices = 0;
    int arguments() const { return static_cast<int>(tensors + matrices + (transform != 0)); }
};

inline Signature signature(const ChipTaskArgs &root) {
    const unsigned start = c1::context(root, true);
    auto spec = start == 8 ? Signature{start, 1867, 1933, 2148, 2364} : Signature{start, 2075, 2141, 2428, 2740};
    spec.transform = c1::transform_mode(root);
    // Short requests have sixteen Post readers. Only Full also needs K on Core zero.
    if (spec.transform == 2) spec.matrices = start == 8 ? 17 : 120;
    if (root.tensor_count() != static_cast<int>(spec.tensors + spec.matrices))
        throw std::invalid_argument("invalid L20 field count");
    return spec;
}
}  // namespace dsv41::c1_full
