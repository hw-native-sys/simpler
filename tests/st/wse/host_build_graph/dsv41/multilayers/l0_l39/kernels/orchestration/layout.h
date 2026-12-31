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

#include "../../../../layers/l20_c1_full/kernels/orchestration/layout.h"
#include "orchestration_api.h"
#include <array>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>

namespace dsv41::backbone {
namespace variants {
enum class Family { swa, c2_full, c2_reuse, c1_full, c1_reindex, c1_reuse };

struct Layer {
    Family family;
    bool compensated_wo, compensated_ffn, c2_gate;

    constexpr bool swa() const { return family == Family::swa; }
    constexpr bool c1() const {
        return family == Family::c1_full || family == Family::c1_reindex || family == Family::c1_reuse;
    }
    constexpr bool full_c1() const { return family == Family::c1_full; }
    constexpr bool rescan() const { return family == Family::c1_reindex; }
    constexpr bool fused_index() const { return family == Family::c2_full; }
    constexpr bool reuse_attention() const { return family == Family::c2_reuse; }
    constexpr bool compensated_query() const { return !swa(); }
};

}  // namespace variants

using c1::StageBudget;
struct Deployment {
    unsigned layer, start;
    const variants::Layer variant;
    std::array<unsigned, 64> query;
    std::array<unsigned, 40> kv;
    std::array<unsigned, 64> pack;
};
struct Column {
    const char *name;
    unsigned core;
    TensorArgType tag;
    DataType dtype;
    uint64_t layers;
    unsigned rank;
    uint32_t shape[4], stride[4];
    unsigned bytes;
};
// Each typed column belongs to one physical core. Only its participating layers consume a row.
using Key = std::pair<std::string_view, unsigned>;
using Fields = std::map<Key, Tensor>;
struct Row : Deployment {
    static constexpr bool managed = true, rotated_wo = true;
    static constexpr unsigned transform = 0;
    bool engram = false;
    static constexpr bool raw_index_angles = true;
    static constexpr bool observe_index_weights = false;
    Fields values, weights, scratch;
    bool has(std::string_view name, unsigned core) const { return values.find({name, core}) != values.end(); }
    explicit Row(const Deployment &deployment) :
        Deployment(deployment) {}
    unsigned rotation_offset() const { return 3 * layer % 10; }
    Tensor operator()(std::string_view name, unsigned core) const {
        if (name == "FA.pages.C1" || name == "FA.pages.C2") name = "FA.pages";
        return require(values, name, core);
    }
    Tensor model(std::string_view stage, unsigned core) const { return require(weights, stage, core); }
    Tensor workspace(std::string_view stage, unsigned core) const { return require(scratch, stage, core); }

private:
    Tensor require(const Fields &fields, std::string_view name, unsigned core) const {
        const auto it = fields.find({name, core});
        if (it == fields.end())
            throw std::invalid_argument(
                "missing L" + std::to_string(layer) + " " + std::string(name) + " core " + std::to_string(core)
            );
        return it->second;
    }
};

inline Tensor layer_view(const Tensor &column, const Column &spec, unsigned index) {
    // Sparse participation keeps an explicit leading dimension even for a single row.
    const std::string_view name = spec.name;
    const bool stacked = name.substr(0, 8) == "Indexer." || name == "rotation";
    if (!stacked && !(spec.layers & (spec.layers - 1))) return column;
    auto row = column.slice(0, index, index + 1);
    return spec.rank > 1 ? row.reshape(spec.shape + 1, spec.rank - 1) : row;
}
}  // namespace dsv41::backbone
