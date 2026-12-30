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
#include <stdexcept>

#include <pto/cpu/linx/runtime.hpp>

#include "wse/pe_identity.h"
#include "wse/sram_read_check.h"

namespace {
using LinxKernel = void (*)(int64_t *);

// Registration initializes this image's binding once, before any PE can invoke it.
LinxKernel bound_linx_kernel(LinxKernel initial = nullptr) {
    static const LinxKernel body = initial;
    return body;
}

void invoke_linx_kernel(int64_t *args) {
    auto *ctx = wse::invocation();
    if (!ctx) throw std::logic_error("WSE kernel requires a bound executor");
    ctx->remote_read = -1;

    // LINX reads this thread-local field inside the kernel image. The WSE calendar owns the calling thread.
    struct RestorePe {
        unsigned previous;
        ~RestorePe() { pto::linx_cpu::peIndex = previous; }
    } restore{pto::linx_cpu::peIndex};
    if (ctx->pe >= 0) pto::linx_cpu::peIndex = static_cast<unsigned>(ctx->pe);
    bound_linx_kernel()(args);
    wse::check_sram_reads();
}
}  // namespace

extern "C" __attribute__((used, visibility("default"))) inline LinxKernel wse_bind_checked_kernel(LinxKernel body) {
    return body && bound_linx_kernel(body) == body ? invoke_linx_kernel : nullptr;
}
