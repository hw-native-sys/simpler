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
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/exchange/indexed_rows.h"
#include "../orchestration/frontend_abi.hpp"
#include "q_path.hpp"

namespace dsv41_frontend {
inline uint8_t *address(int64_t argument) {
    const auto &t = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
}

template <int Width>
inline void project(const Projection &p, uint8_t *base, uint8_t *codes, uint8_t *scales) {
    dsv41_q_path::project_qb_rope<Width>(
        base, reinterpret_cast<__fp8_e4m3 *>(codes), reinterpret_cast<__fp8_e4m3 *>(base + p.weight),
        reinterpret_cast<__fp8_e8m0 *>(scales), reinterpret_cast<__fp8_e8m0 *>(base + p.scales),
        reinterpret_cast<float *>(base + p.sine), reinterpret_cast<float *>(base + p.cosine), p.output, p.channel
    );
}

inline void post(const Post &p, uint8_t *base, uint8_t *sources, uint8_t *control, const wse::BlockGroup &block) {
    const unsigned pe = get_pe_id();
    const auto *table = reinterpret_cast<const peer::Endpoint *>(sources);
    uint8_t *rope = (p.missing[0] || p.missing[1] || p.weight != Absent) ? base : sources;
#ifdef DSV41_C2_FUSED_Q
    if (p.profile != 3) __builtin_trap();
    constexpr unsigned half_bytes = 64 * sizeof(float);
#else
    constexpr unsigned half_bytes = 64 * sizeof(__bf16);
#endif
    const auto offset = p.rope;
    unsigned peer = 0;
    for (unsigned half = 0; half < 2 * p.heads; ++half) {
        if (!((p.missing[half / 32] >> (half % 32)) & 1u)) continue;
        if (peer % 4 == pe)
            exchange::read_indexed_row(table[peer], 0, half_bytes, 1, rope + offset + half_bytes * half);
        ++peer;
    }
    if (p.weight != Absent && !pe) exchange::read_indexed_row(table[peer], 0, 64, 1, base + p.weight);
    if (peer || p.weight != Absent) {
        pipe_sync();
        block.sync();
    }
    auto *output = base + p.record;
#ifdef DSV41_C2_FUSED_Q
    auto *sine = reinterpret_cast<float *>(control + sizeof(Post));
    dsv41_q_path::quantize_fused_q(output, reinterpret_cast<float *>(rope + offset), p.heads, sine, sine + 64);
#else
    auto *input = reinterpret_cast<__bf16 *>(rope + offset);
    if (p.profile == 2) dsv41_q_path::quantize_roped_q(output, input, p.heads);
    else if (p.profile == 0)
        dsv41_q_path::hadamard_quant_q<true>(
            output, input, reinterpret_cast<__bf16 *>(control + p.hadamard), p.heads, p.factor
        );
    else if (p.profile == 1)
        dsv41_q_path::hadamard_quant_q<false>(
            output, input, reinterpret_cast<__bf16 *>(control + p.hadamard), p.heads, p.factor
        );
    else __builtin_trap();
#endif
}
}  // namespace dsv41_frontend

extern "C" void frontend_entry4threads(int64_t *args) {
    using namespace dsv41_frontend;
    operator_linx::invoke(args, [&] {
        uint8_t *base = address(args[0]), *source = address(args[1]), *control = address(args[2]);
        if (args[3] == 1) {
            const auto *tasks = reinterpret_cast<const Projection *>(base);
            for (unsigned i = 0; i < tasks[0].count; ++i) {
                const auto &p = tasks[i];
                if (p.width == 1280) project<1280>(p, base, source, control);
                else if (p.width == 128) project<128>(p, base, source, control);
                else __builtin_trap();
            }
        } else if ((args[3] & 0xff) == 2) {
            const auto *tasks = reinterpret_cast<const Post *>(control);
            const auto block = wse::init_block_group(args);
            const unsigned lease = args[3] >> 8;
            if (lease) {
                pipe_sync();
                wse::init_group(args, lease - 1).sync();
            }
            for (unsigned i = 0; i < tasks[0].count; ++i)
                post(tasks[i], base, source, control, block);
            if (lease) {
                pipe_sync();
                wse::init_group(args, lease - 1).sync();
            }
        } else __builtin_trap();
        pipe_sync();
    });
}
extern "C" void kernel_entry(int64_t *args) { frontend_entry4threads(args); }
