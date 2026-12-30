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

// ── Entry Contracts ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

namespace {
using namespace dsv41::sparse_attn;
enum class Request { Local, Segments, ExternalRoots };
void submit_attention(const ChipTaskArgs &root, Request request);
}  // namespace

// ── Program Entries ───────────────────

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) { submit_attention(root, Request::Local); }

extern "C" void paged_attention_entry(const ChipTaskArgs &root) { submit_attention(root, Request::Segments); }

extern "C" void external_attention_entry(const ChipTaskArgs &root) { submit_attention(root, Request::ExternalRoots); }

// ── Argument Decoding ─────────────────

namespace {
void submit_attention(const ChipTaskArgs &root, Request request) {
    const bool local = request == Request::Local, external = request == Request::ExternalRoots;
    const unsigned controls = local ? 11 : external ? 20 : 19;
    if (unsigned(root.scalar_count()) != controls) throw std::invalid_argument("invalid standalone FA placement");
    FaInputs f{};
    unsigned tensor = 0, scalar = 0;
    if (local) decode_direct(f, root, tensor, scalar);
    else decode_paged(f, root, tensor, scalar, false, external);
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("unexpected FA fields");
    orchestrate(
        [](uint32_t group, const std::vector<wse::GroupEndpoint> &members, bool) {
            rt_define_wse_domain_group(group, members);
            if (rt_is_fatal()) throw std::runtime_error("failed to define FA head");
        },
        f, {}
    );
}
}  // namespace
