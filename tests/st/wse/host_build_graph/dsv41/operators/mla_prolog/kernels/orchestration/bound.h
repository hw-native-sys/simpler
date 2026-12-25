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
#include "deploy.h"
#include "mla_bindings.h"

namespace dsv41::mla_prolog {

struct BoundFront {
    orchestration::RootViewPtr hc, qkv, cache, hidden, qr, query, qa;
};

template <class Args>
inline BoundFront bind_front(const Args &root) {
    namespace b = dsv41::mla_prolog::bindings;
    return {b::hc(root), b::qkv(root), b::cache(root), b::hidden(root), b::qr(root), b::query(root), b::qa(root)};
}

template <class Args>
inline orchestration::Tasks
deploy_bound(orchestration::Composition &graph, const Args &root, const orchestration::Tasks &incoming = {}) {
    const auto front = bind_front(root);
    return deploy(
        graph, *front.hc, *front.qa, *front.qkv, *front.cache, *front.hidden, *front.qr, *front.query, incoming
    );
}
}  // namespace dsv41::mla_prolog
