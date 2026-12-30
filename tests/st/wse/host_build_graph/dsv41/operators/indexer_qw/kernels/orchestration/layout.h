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
#include <cstdint>
#include <array>
#include <stdexcept>
#include "orchestration_api.h"
#include "../../../retrieval/kernels/orchestration/layout.h"
namespace dsv41::indexer_qw {
using simpler::hbg::Tensor;
struct IndexInputs {
    bool c1 = false;
    unsigned transform = 0;
    std::array<Tensor, 120> ht;
    unsigned rope_bytes() const { return transform ? 16384 : 64 * half(); }
    bool managed = false;
    unsigned kernel = 130;
    bool independent = false;
    std::array<unsigned, 120> placement;
    std::array<unsigned, 64> query_owner;
    unsigned physical(unsigned o) const { return independent ? placement[o] : 36 * (o / 30) + o % 30; }
    unsigned model_start() const { return independent ? 0 : 4096; }
    unsigned w_owner = 0;
    std::array<Tensor, 120> sine, cosine;
    unsigned half() const { return c1 ? 128 : 256; }
    const ChipTaskArgs *root;
    std::array<Tensor, 120> models, workspace, scan_q, scan_w, angles;
    std::array<Tensor, 80> norm;
    std::array<Tensor, 64> qr;
    std::array<unsigned, 64> query_cores;
    Tensor result;
    std::array<unsigned, 120> rank, token, receivers;
    unsigned count;
};
inline unsigned core(unsigned o) { return 36 * (o / 30) + o % 30; }
inline unsigned owner(unsigned k) { return 30 * (k / 36) + k % 36; }
inline unsigned projection_bytes(const IndexInputs &f, unsigned o) {
    return (o % 30 < 20 ? 4096 : 0) + (f.rank[o] < 64 ? 84480 : 0);
}
inline unsigned weight_bytes(const IndexInputs &f, unsigned o) {
    return projection_bytes(f, o) + (f.transform == 1 && f.token[o] < 8 ? 32768 : 0);
}
inline unsigned qb_start(const IndexInputs &f, unsigned o) {
    return !f.independent && o % 30 < 20 ? 17408 + (o == f.w_owner ? 1024 : 0) : 0;
}
inline unsigned rope_start(const IndexInputs &f, unsigned o) {
    return qb_start(f, o) + (f.rank[o] < 64 ? 64 + f.half() * (8 - (f.token[o] < 8)) : 0);
}
inline unsigned workspace_bytes(const IndexInputs &f, unsigned o) {
    return rope_start(f, o) + (f.token[o] < 8 ? f.rope_bytes() + 24576 : 0);
}
inline unsigned half_offset(const IndexInputs &f, unsigned o, unsigned token) {
    if (f.token[o] == token) return rope_start(f, o) + f.half() * f.rank[o];
    return qb_start(f, o) + 64 + f.half() * (token - (token > f.token[o]));
}
}  // namespace dsv41::indexer_qw
