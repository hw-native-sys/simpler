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
#include <array>
#include <cstring>
#include <string>
#include <map>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace dsv41::c1_chain {
struct Deployment {
    unsigned layer, start;
    std::array<unsigned, 64> query;
    std::array<unsigned, 40> kv;
    std::array<unsigned, 64> pack;
    std::array<unsigned, 120> wo_input, wo_projection, hc_ffn, gate, ffn;
    unsigned projection_group, hc_group;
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
struct Segment {
    unsigned layer;
    const char *stage;
    unsigned core;
    bool weight;
    unsigned offset, size;
};

// Each typed column belongs to one physical core. Only its participating layers consume a row.
using Key = std::pair<std::string_view, unsigned>;
using Fields = std::map<Key, Tensor>;
struct Row : Deployment {
    const ChipTaskArgs &root;
    static constexpr bool managed = false, rotated_wo = false;
    bool remapped = false;
    unsigned transform = 0;
    Fields values, weights, scratch;
    Row(const Deployment &deployment, const ChipTaskArgs &root) :
        Deployment(deployment),
        root(root) {}
    Tensor operator()(std::string_view name, unsigned core) const {
        if (name == "Scan.pages.C1") name = layer == 20 ? "Scan.pages.C1.F" : "Scan.pages.C1.R";
        const auto it = values.find({name, core});
        if (it == values.end())
            throw std::invalid_argument(
                "missing L" + std::to_string(layer) + " " + std::string(name) + " core " + std::to_string(core)
            );
        return it->second;
    }
    Tensor model(std::string_view stage, unsigned core) const { return weights.at({stage, core}); }
    Tensor workspace(std::string_view stage, unsigned core) const { return scratch.at({stage, core}); }
};

inline Tensor layer_view(const Tensor &column, const Column &spec, unsigned index) {
    if (!std::strcmp(spec.name, "fa_length")) return column.slice(0, 4 * index, 4 * index + 4);
    if (spec.layers && !(spec.layers & (spec.layers - 1))) return column;
    auto row = column.slice(0, index, index + 1);
    return spec.rank > 1 ? row.reshape(spec.shape + 1, spec.rank - 1) : row;
}
}  // namespace dsv41::c1_chain
