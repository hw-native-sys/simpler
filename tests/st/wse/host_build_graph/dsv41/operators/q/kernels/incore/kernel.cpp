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

#include "../orchestration/frontend_abi.hpp"
#include "q_path.hpp"

using namespace dsv41_frontend;
template <class T>
static T *ptr(uint64_t a) {
    return reinterpret_cast<T *>(a);
}

extern "C" void frontend_entry4threads(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
        uint64_t local = arena.buffer.addr + arena.start_offset;
        const auto &metadata = *reinterpret_cast<const Tensor *>(args[1]);
        const auto *offsets = reinterpret_cast<const uint64_t *>(metadata.buffer.addr + metadata.start_offset);
        const auto &a = *reinterpret_cast<const Offsets *>(offsets);
        const auto stage = args[2];
        const Header &h = *ptr<Header>(local + a.header);
#ifdef DSV41_C2_FUSED_Q
        if (h.mode == 1 && h.quant_mode != 3) __builtin_trap();
#else
        if (h.mode == 1 && h.quant_mode > 2) __builtin_trap();
#endif
        const Task *tasks = ptr<Task>(local + a.tasks);
        uint8_t *source = ptr<uint8_t>(local + a.source);
        uint8_t *destination = ptr<uint8_t>(local + a.destination);
        if (stage > 2) __builtin_trap();
        // QR arrives already quantized by the upstream quant_q_b. No QR quant task.
        if (stage == 1 && h.mode == 1) {
            for (int i = 0; i < h.qb_tasks; ++i) {
                const auto &t = tasks[h.qr_tasks + i];
                // Gather writes the physical M64 input directly, including separate scales.
                auto *x = reinterpret_cast<__fp8_e4m3 *>(destination + 64);
                auto *sx = reinterpret_cast<__fp8_e8m0 *>(destination + 64 + 64 * h.qr_width);
                auto *w = ptr<__fp8_e4m3>(local + a.qb_weights) + i * 64 * h.qr_width;
                auto *sw = ptr<__fp8_e8m0>(local + a.qb_scales) + i * 64 * (h.qr_width / 32);
                auto *out = reinterpret_cast<__bf16 *>(source + h.phase_stride + 64);
                if (h.qr_width == 1280)
                    dsv41_q_path::project_qb_rope<1280>(
                        out, x, w, sx, sw, ptr<float>(local + a.sine), ptr<float>(local + a.cosine), t.row_begin,
                        t.row_end, t.channel_begin, h.heads * 128
                    );
                else
                    dsv41_q_path::project_qb_rope<128>(
                        out, x, w, sx, sw, ptr<float>(local + a.sine), ptr<float>(local + a.cosine), t.row_begin,
                        t.row_end, t.channel_begin, h.heads * 128
                    );
            }
        }
        if (stage == 2 && h.mode == 1) {
            // H and normalization are explicit input values. The scalar factor occupies
            // sine's padded row 8 and is control metadata, not a tensor reduction.
#ifndef DSV41_C2_FUSED_Q
            float norm = h.quant_mode == 2 || !h.post_tasks ? 1.f : ptr<float>(local + a.sine)[8 * 64];
#endif
            for (int i = 0; i < h.post_tasks; ++i) {
                int q = tasks[h.qr_tasks + h.qb_tasks + i].row_begin;
#ifdef DSV41_C2_FUSED_Q
                auto *input = ptr<float>(local + a.destination + h.phase_stride + 64) + q * h.heads * 128;
                auto *output = ptr<uint8_t>(local + a.records) + 64 + q * h.heads * 68;
                dsv41_q_path::quantize_fused_q(
                    output, input, h.heads, ptr<float>(local + a.sine) + 64 * q, ptr<float>(local + a.cosine) + 64 * q
                );
#else
                auto *input = reinterpret_cast<__bf16 *>(destination + h.phase_stride + 64 + q * 64 * 128 * 2);
                auto *output = ptr<uint8_t>(local + a.records) + 64 + q * h.heads * 68;
                if (h.quant_mode == 2) dsv41_q_path::quantize_roped_q(output, input, h.heads);
                else if (h.quant_mode == 0)
                    dsv41_q_path::hadamard_quant_q<true>(output, input, ptr<__bf16>(local + a.hadamard), h.heads, norm);
                else
                    dsv41_q_path::hadamard_quant_q<false>(
                        output, input, ptr<__bf16>(local + a.hadamard), h.heads, norm
                    );
#endif
            }
        }
    });
}
extern "C" void kernel_entry(int64_t *args) { frontend_entry4threads(args); }
