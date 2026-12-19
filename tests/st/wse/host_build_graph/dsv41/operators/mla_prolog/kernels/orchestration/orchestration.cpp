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
#include "deploy.h"
#include "mla_bindings.h"
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = dsv41::mla_prolog::bindings::SignatureSize};
}
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    dsv41::orchestration::Composition graph;
    auto hc = dsv41::mla_prolog::bindings::hc(args), qa = dsv41::mla_prolog::bindings::qa(args);
    auto qkv = dsv41::mla_prolog::bindings::qkv(args), cache = dsv41::mla_prolog::bindings::cache(args);
    auto hidden = dsv41::mla_prolog::bindings::hidden(args), qr = dsv41::mla_prolog::bindings::qr(args);
    auto query = dsv41::mla_prolog::bindings::query(args);
    dsv41::mla_prolog::deploy(
        graph, {hc->value, qa->value, qkv->value, cache->value, hidden->value, qr->value, query->value}
    );
}
