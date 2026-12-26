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

#include "../operators/q/kernels/orchestration/deploy.h"
#include "../operators/weights/kernels/orchestration/deploy.h"

namespace dsv41::index_qw {
using orchestration::Composition;
using orchestration::Tasks;

inline Tasks deploy_weights(Composition &graph, const ChipTaskArgs &args, const Tasks &norm) {
    if (norm.empty() || args.scalar<unsigned>(2) != 131 || args.scalar<unsigned>(3) != 3)
        throw std::invalid_argument("Indexer weights require the HC normalization and Group 3");
    return weights::deploy(graph, args, norm);
}
inline Tasks deploy_qb(Composition &graph, const ChipTaskArgs &args, const Tasks &qr) {
    if (qr.empty() || args.scalar<unsigned>(0) != 16 || args.scalar<unsigned>(1) != 1 ||
        args.scalar<unsigned>(2) != 130)
        throw std::invalid_argument("Indexer projection requires the QR delivery");
    return q::deploy(graph, args, qr);
}
inline Tasks deploy_post(
    Composition &graph, const ChipTaskArgs &args, const Tasks &qb, const Tasks &weights_ready, const Tasks &visible
) {
    if (qb.empty() || weights_ready.empty() || visible.empty() || args.scalar<unsigned>(1) != 2 ||
        args.scalar<unsigned>(2) != 130)
        throw std::invalid_argument("Indexer postprocessing requires both projections and full-die visibility");
    return q::deploy(graph, args, orchestration::joined(orchestration::joined(qb, weights_ready), visible));
}
inline Tasks deploy(Composition &graph, const ChipTaskArgs &w, const ChipTaskArgs &q, const ChipTaskArgs &post) {
    if (w.scalar<unsigned>(2) != 131 || q.scalar<unsigned>(2) != 130 || post.scalar<unsigned>(2) != 130 ||
        post.scalar_count() != dsv41::q::Scalars + 6 || post.scalar<unsigned>(1) != 2)
        throw std::invalid_argument("Indexer requires its projection, reduction and synchronized Post arguments");
    const auto reduced = weights::deploy(graph, w);
    const auto projected = dsv41::q::deploy(graph, q);
    return dsv41::q::deploy(graph, post, orchestration::joined(projected, reduced));
}
}  // namespace dsv41::index_qw
