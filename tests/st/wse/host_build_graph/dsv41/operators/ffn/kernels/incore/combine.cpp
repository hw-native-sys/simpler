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

using namespace pto;

namespace {
using BF = __bf16;
constexpr unsigned tokens = 8, local_experts = 3, top_k = 6, width = 64, streams = 4, tile_width = 32;
using BFVec = VecTileM32<BF, 1, tile_width>;
using Vec = VecTileM32<float, 1, tile_width>;
using BFMem = global_tensor<BF, RowMajor<1, tile_width>>;

struct Origin {
    uint32_t rank, token;
};
struct Selection {
    int32_t ids[top_k];
    float weights[top_k];
};
struct SlotSource {
    BF *rows;
    const uint64_t *count;
    const Origin *origins;
};
static_assert(sizeof(SlotSource) == 24);
static_assert(sizeof(Origin) == 8 && sizeof(Selection) == 48);

unsigned find_local_row(const SlotSource &source, unsigned token, unsigned capacity) {
    const auto count = *source.count;
    if (count > capacity) __builtin_trap();
    unsigned found = capacity;
    for (unsigned row = 0; row < count; ++row) {
        const auto &origin = source.origins[row];
        if (origin.rank == 0 && origin.token == token) {
            if (found != capacity) __builtin_trap();
            found = row;
        }
    }
    if (found == capacity) __builtin_trap();
    return found;
}

template <class T>
T *at(uint64_t base, uint64_t offset) {
    return reinterpret_cast<T *>(base + offset);
}

__attribute__((always_inline)) inline void load_bf16(Vec &values, BF *source) {
    BFVec bits;
    BFMem memory(source);
    TLOAD(bits, memory);
    TCVT(values, bits);
}

__attribute__((always_inline)) inline void round_bf16(Vec &values) {
    BFVec rounded;
    TCVT(rounded, values);
    TCVT(values, rounded);
}

__attribute__((always_inline)) inline void
finish_half(Vec &routed, BF *shared, BF *post_z, const float *coeff, BF *output) {
    // Decode EP produces BF16 routed output before the model adds shared in BF16.
    round_bf16(routed);
    Vec moe;
    load_bf16(moe, shared);
    TADD(moe, routed, moe);
    round_bf16(moe);

    // The four output streams use the same input tiles and distinct coefficients.
    Vec z0, z1, z2, z3;
    load_bf16(z0, post_z);
    load_bf16(z1, post_z + width);
    load_bf16(z2, post_z + 2 * width);
    load_bf16(z3, post_z + 3 * width);
    for (unsigned out = 0; out < streams; ++out) {
        Vec residual, weighted;
        TMULS(residual, z0, coeff[8 + out]);
        TMULS(weighted, z1, coeff[12 + out]);
        TADD(residual, residual, weighted);
        TMULS(weighted, z2, coeff[16 + out]);
        TADD(residual, residual, weighted);
        TMULS(weighted, z3, coeff[20 + out]);
        TADD(residual, residual, weighted);

        Vec contribution;
        TMULS(contribution, moe, coeff[4 + out]);
        TADD(contribution, contribution, residual);
        BFVec result;
        TCVT(result, contribution);
        BFMem dest(output + out * width);
        TSTORE(dest, result);
    }
}
}  // namespace

void combine_expert_residual(
    const SlotSource *sources, const Selection *const *selections, BF *remote, unsigned capacity, BF *post_z,
    float *coefficients, BF *output, float *pre_mix, unsigned pe
) {
    for (unsigned token = pe; token < tokens; token += 4) {
        Vec low, high;
        TEXPANDS(low, 0.0f);
        TEXPANDS(high, 0.0f);
        const auto &choice = *selections[token];
        unsigned seen = 0;
        for (unsigned k = 0; k < top_k; ++k) {
            const auto expert = static_cast<unsigned>(choice.ids[k]);
            if (expert >= top_k || (seen & (1u << expert))) __builtin_trap();
            seen |= 1u << expert;

            BF *values;
            if (expert < local_experts) {
                const auto &source = sources[expert];
                const unsigned row = find_local_row(source, token, capacity);
                values = source.rows + row * width;
            } else {
                values = remote + (token * (top_k - local_experts) + expert - local_experts) * width;
            }
            Vec low_values, high_values;
            load_bf16(low_values, values);
            load_bf16(high_values, values + tile_width);
            const float weight = choice.weights[k];
            TMULS(low_values, low_values, weight);
            TMULS(high_values, high_values, weight);
            TADD(low, low, low_values);
            TADD(high, high, high_values);
        }
        const auto &shared = sources[local_experts];
        const unsigned shared_row = find_local_row(shared, token, capacity);
        auto *shared_values = shared.rows + shared_row * (2 * width);

        const float *coeff = coefficients + token * 24;
        for (unsigned stream = 0; stream < streams; ++stream)
            pre_mix[token * streams + stream] = coeff[stream];

        const unsigned offset = token * streams * width;
        finish_half(low, shared_values, post_z + offset, coeff, output + offset);
        finish_half(
            high, shared_values + tile_width, post_z + offset + tile_width, coeff, output + offset + tile_width
        );
    }
}

namespace {
template <class T>
T *pointer(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset);
}
}  // namespace
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = pointer<uint8_t>(args[0]);
    const auto *offset = pointer<uint64_t>(args[1]);
    operator_linx::invoke(args, [&] {
        combine_expert_residual(
            reinterpret_cast<const SlotSource *>(arena + offset[0]),
            reinterpret_cast<const Selection *const *>(arena + offset[1]), reinterpret_cast<BF *>(arena + offset[2]),
            args[8], reinterpret_cast<BF *>(arena + offset[3]), reinterpret_cast<float *>(arena + offset[4]),
            reinterpret_cast<BF *>(arena + offset[5]), reinterpret_cast<float *>(arena + offset[6]), get_pe_id()
        );
    });
}
